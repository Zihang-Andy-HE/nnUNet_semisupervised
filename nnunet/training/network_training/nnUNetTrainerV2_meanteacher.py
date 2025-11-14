from collections import OrderedDict
import copy
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch import nn
from torch.cuda.amp import autocast

from nnunet.training.data_augmentation.data_augmentation_moreDA import get_moreDA_augmentation
from nnunet.training.loss_functions.deep_supervision import MultipleOutputLoss2
from nnunet.utilities.to_torch import maybe_to_torch, to_cuda
from nnunet.network_architecture.generic_UNet import Generic_UNet
from nnunet.network_architecture.initialization import InitWeights_He
from nnunet.network_architecture.neural_network import SegmentationNetwork
from nnunet.training.data_augmentation.default_data_augmentation import default_2D_augmentation_params, \
    default_3D_augmentation_params, get_patch_size
from nnunet.training.dataloading.dataset_loading import unpack_dataset
from nnunet.training.network_training.nnUNetTrainer import nnUNetTrainer
from nnunet.utilities.nd_softmax import softmax_helper
from nnunet.training.learning_rate.poly_lr import poly_lr
from nnunet.training.dataloading.dataset_loading import DataLoader3D, DataLoader2D
from batchgenerators.utilities.file_and_folder_operations import *
import math

from contextlib import nullcontext
import torch.nn.functional as F
from torch.amp import autocast as amp_autocast  # 新API

class nnUNetTrainerV2_meanteacher(nnUNetTrainer):
    """
    基于 nnUNetTrainerV2 的 Mean Teacher 半监督训练器。
    """
    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None,
                 batch_dice=True, stage=None, unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory,
                         batch_dice, stage, unpack_data, deterministic, fp16)
        self.max_num_epochs = 500
        self.initial_lr = 1e-2
        self.deep_supervision_scales = None
        self.ds_loss_weights = None
        self.pin_memory = True

        # Mean Teacher 特有参数
        self.ema_decay = 0.99                # EMA 衰减系数
        self.consistency_weight = 1.0        # 一致性损失初始权重
        self.rampup_epochs = 80             # 一致性权重 ramp-up 期（取决于数据规模和任务）
        self.teacher_network = None         # 教师模型占位符
        self.tr_gen_unlab = None           # 无标签数据生成器

        # 保存无标签数据路径
        self.unlabeled_keys = None
        self.unlabeled_data_dir = None

    def initialize(self, training=True, force_load_plans=False):
        super().initialize(training, force_load_plans)  # 调用父类初始化（数据准备、网络创建等）

        # --- Mean Teacher: 创建教师模型 ---
        # 确保网络已初始化
        assert self.network is not None, "Network must be initialized before creating teacher"
        self.teacher_network = copy.deepcopy(self.network)  # 复制学生网络
        self.teacher_network.eval()  # 教师模式，不使用 dropout 等
        for p in self.teacher_network.parameters():
            p.requires_grad = False
        # 构建无标签数据集（最小实现：假设与 self.dataset 同目录结构）
        self.dataset_unlab = OrderedDict()
        if getattr(self, "unlabeled_keys", None):
            for k in self.unlabeled_keys:
                if k in self.dataset:  # 若无标签样本恰好在 dataset（已预处理）里
                    self.dataset_unlab[k] = self.dataset[k]
                else:
                    # 若不在，则你需要自己根据预处理路径构建条目；这里给出一个兜底示例
                    # 注意：请将 path 替换为你的实际预处理 npz 路径
                    base_unlab = getattr(self, "unlabeled_preprocessed_dir", None)
                    if base_unlab is None:
                        base_unlab = self.folder_with_preprocessed_data  # 兜底（但我们希望传自定义路径）
                    data_p = join(base_unlab, f"{k}.npz")
                    self.dataset_unlab[k] = {'data_file': data_p, 'properties': {}}

            # 准备 patch size（与 nnUNet 默认做法一致）
            ps_sample = self.data_aug_params['patch_size_for_spatialtransform']  # 采样用的 patch
            final_ps = self.patch_size if hasattr(self, 'patch_size') else ps_sample  # 网络期望的最终 patch

            if self.threeD:
                # DataLoader3D(data, patch_size, final_patch_size, batch_size, has_prev_stage=False, oversample_foreground_percent=0.0, ...)
                self.dl_tr_unlab = DataLoader3D(
                    self.dataset_unlab, ps_sample, final_ps, self.batch_size,
                    has_prev_stage=False, oversample_foreground_percent=0.0,
                    pad_mode="constant", pad_sides=None
                )
            else:
                # DataLoader2D 的签名与你本仓库一致（通常同 DataLoader3D）
                self.dl_tr_unlab = DataLoader2D(
                    self.dataset_unlab, ps_sample, final_ps, self.batch_size,
                    has_prev_stage=False, oversample_foreground_percent=0.0,
                    pad_mode="constant", pad_sides=None
                )

            # 仅需训练增强（不需要 target）
            self.tr_gen_unlab, _ = get_moreDA_augmentation(
                self.dl_tr_unlab, None,
                self.data_aug_params['patch_size_for_spatialtransform'],
                self.data_aug_params,
                deep_supervision_scales=self.deep_supervision_scales,
                pin_memory=self.pin_memory,
                use_nondetMultiThreadedAugmenter=False
            )

        else:
            self.tr_gen_unlab = None


    def initialize_network(self):
        """
        重写网络初始化，创建学生模型（与原始 nnUNetTrainerV2 一致）。
        """
        super().initialize_network()  # 使用父类初始化网络
        # 学生网络已经在父类创建，此处不必重复创建。

    def initialize_optimizer_and_scheduler(self):
        """
        使用 SGD 优化器（与 nnUNetTrainerV2 一致），不使用默认 lr_scheduler。
        """
        assert self.network is not None, "self.initialize_network must be called first"
        self.optimizer = torch.optim.SGD(self.network.parameters(),
                                         self.initial_lr,
                                         weight_decay=self.weight_decay,
                                         momentum=0.99,
                                         nesterov=True)
        self.lr_scheduler = None

    def run_online_evaluation(self, output, target):
        """
        保持与 nnUNetTrainerV2 一致，仅对最高分辨率输出评价。
        """
        return super().run_online_evaluation(output[0], target[0])

    def maybe_update_lr(self):
        """
        使用多项式学习率衰减（PolyLR），按需更新学习率。
        """
        super().maybe_update_lr()

    def _sigmoid_rampup(self, current, rampup_length):
        """
        Sigmoid ramp-up 函数：从 0 平滑增长到 1。
        """
        if rampup_length == 0:
            return 1.0
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(math.exp(-5.0 * phase * phase))

    def update_ema(self):
        """
        以 self.ema_decay 更新教师模型参数。
        """
        alpha = self.ema_decay
        for t_param, s_param in zip(self.teacher_network.parameters(), self.network.parameters()):
            t_param.data.mul_(alpha).add_(s_param.data * (1 - alpha))

    def run_iteration(self, data_generator, do_backprop=True, run_online_evaluation=False):
        # ------- 1) 有标签 batch -------
        data_dict = next(data_generator)
        data = maybe_to_torch(data_dict['data'])
        target = maybe_to_torch(data_dict['target'])
        if torch.cuda.is_available():
            data, target = to_cuda(data), to_cuda(target)

        self.optimizer.zero_grad()

        ac = amp_autocast('cuda') if (self.fp16 and torch.cuda.is_available()) else nullcontext()
        with ac:
            out_sup = self.network(data)
            # 统一：若是深监督，取最高分辨率
            if isinstance(out_sup, (list, tuple)):
                student_out_sup = out_sup[0]
            else:
                student_out_sup = out_sup
            loss_sup = self.loss(out_sup, target)  # 注意：supervised 仍用全层输出给 deep supervision 的 loss

        # ------- 2) 无标签 batch（若提供） -------
        loss_cons = student_out_sup.new_tensor(0.0)
        if self.tr_gen_unlab is not None:
            u_dict = next(self.tr_gen_unlab)
            u_img = maybe_to_torch(u_dict['data'])
            if torch.cuda.is_available():
                u_img = to_cuda(u_img)

            # 学生：强增强路径
            with ac:
                out_stu = self.network(u_img)
                if isinstance(out_stu, (list, tuple)):
                    out_stu = out_stu[0]

            # 教师：eval + no_grad；与学生保持相同 autocast 以对齐 dtype
            self.teacher_network.eval()
            with torch.no_grad():
                with ac:
                    out_tea = self.teacher_network(u_img)
                    if isinstance(out_tea, (list, tuple)):
                        out_tea = out_tea[0]

            # Softmax 概率 & 对齐 dtype/形状
            stu_prob = softmax_helper(out_stu)              # [B, C, ...]
            tea_prob = softmax_helper(out_tea)              # [B, C, ...]
            if tea_prob.dtype != stu_prob.dtype:
                tea_prob = tea_prob.to(stu_prob.dtype)

            # 一致性损失（逐像素 MSE；你也可以改 KL）
            # 这里确保两者 shape 完全一致，避免广播！
            assert stu_prob.shape == tea_prob.shape, f"consistency shape mismatch: {stu_prob.shape} vs {tea_prob.shape}"
            loss_cons = F.mse_loss(stu_prob, tea_prob)

        # ------- 3) 合并损失 + 反传 -------
        lam = self.consistency_weight * self._sigmoid_rampup(self.epoch, self.rampup_epochs)
        total_loss = loss_sup + lam * loss_cons

        if do_backprop:
            if self.fp16:
                self.amp_grad_scaler.scale(total_loss).backward()
                self.amp_grad_scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                self.amp_grad_scaler.step(self.optimizer)
                self.amp_grad_scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                self.optimizer.step()
            # EMA 更新教师
            self.update_ema()

        if run_online_evaluation:
            super().run_online_evaluation(student_out_sup, target)

        return total_loss.detach().float().cpu().numpy()
    def on_epoch_end(self):
        continue_training = super().on_epoch_end()
        return continue_training

    def run_training(self):
        """
        确保在训练开始时设置正确的 lr，并开启深度监督。
        """
        self.maybe_update_lr()
        ds = self.network.do_ds
        self.network.do_ds = True
        ret = super().run_training()
        self.network.do_ds = ds
        return ret
