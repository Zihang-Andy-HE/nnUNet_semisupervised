#    Copyright 2020 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


import argparse
from copy import deepcopy
from typing import Tuple, Union, List

import numpy as np
from batchgenerators.augmentations.utils import resize_segmentation
from nnunet.inference.segmentation_export_cp1 import save_segmentation_nifti_from_softmax, save_segmentation_nifti, save_probability_map
from batchgenerators.utilities.file_and_folder_operations import *
import sys
if 'win' in sys.platform:
    #fix for windows platform
    import pathos
    Process = pathos.helpers.mp.Process
    Queue = pathos.helpers.mp.Queue
else:
    from multiprocessing import Process, Queue
import torch
import SimpleITK as sitk
import shutil
from multiprocessing import Pool
from nnunet.postprocessing.connected_components import load_remove_save, load_postprocessing
from nnunet.training.model_restore import load_model_and_checkpoint_files
from nnunet.training.network_training.nnUNetTrainer import nnUNetTrainer
from nnunet.utilities.one_hot_encoding import to_one_hot

import gc
import traceback

def preprocess_save_to_queue(preprocess_fn, q, list_of_lists, output_files, segs_from_prev_stage, classes,
                             transpose_forward):
    # suppress output
    # sys.stdout = open(os.devnull, 'w')

    errors_in = []
    for i, l in enumerate(list_of_lists):
        try:
            output_file = output_files[i]
            print("preprocessing", output_file)
            d, _, dct = preprocess_fn(l)
            # print(output_file, dct)
            if segs_from_prev_stage[i] is not None:
                assert isfile(segs_from_prev_stage[i]) and segs_from_prev_stage[i].endswith(
                    ".nii.gz"), "segs_from_prev_stage" \
                                " must point to a " \
                                "segmentation file"
                seg_prev = sitk.GetArrayFromImage(sitk.ReadImage(segs_from_prev_stage[i]))
                # check to see if shapes match
                img = sitk.GetArrayFromImage(sitk.ReadImage(l[0]))
                assert all([i == j for i, j in zip(seg_prev.shape, img.shape)]), "image and segmentation from previous " \
                                                                                 "stage don't have the same pixel array " \
                                                                                 "shape! image: %s, seg_prev: %s" % \
                                                                                 (l[0], segs_from_prev_stage[i])
                seg_prev = seg_prev.transpose(transpose_forward)
                seg_reshaped = resize_segmentation(seg_prev, d.shape[1:], order=1)
                seg_reshaped = to_one_hot(seg_reshaped, classes)
                d = np.vstack((d, seg_reshaped)).astype(np.float32)
            """There is a problem with python process communication that prevents us from communicating objects 
            larger than 2 GB between processes (basically when the length of the pickle string that will be sent is 
            communicated by the multiprocessing.Pipe object then the placeholder (I think) does not allow for long 
            enough strings (lol). This could be fixed by changing i to l (for long) but that would require manually 
            patching system python code. We circumvent that problem here by saving softmax_pred to a npy file that will 
            then be read (and finally deleted) by the Process. save_segmentation_nifti_from_softmax can take either 
            filename or np.ndarray and will handle this automatically"""
            print(d.shape)
            if np.prod(d.shape) > (2e9 / 4 * 0.85):  # *0.85 just to be save, 4 because float32 is 4 bytes
                print(
                    "This output is too large for python process-process communication. "
                    "Saving output temporarily to disk")
                np.save(output_file[:-7] + ".npy", d)
                d = output_file[:-7] + ".npy"
            q.put((output_file, (d, dct)))
        except KeyboardInterrupt:
            raise KeyboardInterrupt
        except Exception as e:
            print("error in", l)
            print(e)
    q.put("end")
    if len(errors_in) > 0:
        print("There were some errors in the following cases:", errors_in)
        print("These cases were ignored.")
    else:
        print("This worker has ended successfully, no errors to report")
    # restore output
    # sys.stdout = sys.__stdout__


def preprocess_multithreaded(trainer, list_of_lists, output_files, num_processes=2, segs_from_prev_stage=None):
    if segs_from_prev_stage is None:
        segs_from_prev_stage = [None] * len(list_of_lists)

    num_processes = min(len(list_of_lists), num_processes)

    classes = list(range(1, trainer.num_classes))
    assert isinstance(trainer, nnUNetTrainer)
    q = Queue(1)
    processes = []
    for i in range(num_processes):
        pr = Process(target=preprocess_save_to_queue, args=(trainer.preprocess_patient, q,
                                                            list_of_lists[i::num_processes],
                                                            output_files[i::num_processes],
                                                            segs_from_prev_stage[i::num_processes],
                                                            classes, trainer.plans['transpose_forward']))
        pr.start()
        processes.append(pr)

    try:
        end_ctr = 0
        while end_ctr != num_processes:
            item = q.get()
            if item == "end":
                end_ctr += 1
                continue
            else:
                yield item

    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()  # this should not happen but better safe than sorry right
            p.join()

        q.close()


def predict_cases(model, list_of_lists, output_filenames, folds, save_npz, num_threads_preprocessing,
                  num_threads_nifti_save, segs_from_prev_stage=None, do_tta=True, mixed_precision=True,
                  overwrite_existing=False,
                  all_in_gpu=False, step_size=0.5, checkpoint_name="model_final_checkpoint",
                  segmentation_export_kwargs: dict = None, disable_postprocessing: bool = False):
    """
    :param model: 模型文件夹路径
    :param list_of_lists: 输入文件列表
    :param output_filenames: 输出文件列表
    :param folds: 使用的模型折数
    :param save_npz: 是否保存npz文件
    :param num_threads_preprocessing: 预处理线程数
    :param num_threads_nifti_save: 保存nifti文件的线程数
    :param segs_from_prev_stage: 上一阶段的预测结果
    :param do_tta: 是否使用测试时增强
    :param mixed_precision: 是否使用混合精度
    :param overwrite_existing: 是否覆盖已存在的文件
    :param all_in_gpu: 是否全部在GPU中处理
    :param step_size: 滑动窗口步长
    :param checkpoint_name: 检查点名称
    :param segmentation_export_kwargs: 分割导出参数
    :param disable_postprocessing: 是否禁用后处理
    """
    assert len(list_of_lists) == len(output_filenames)
    if segs_from_prev_stage is not None: assert len(segs_from_prev_stage) == len(output_filenames)

    pool = Pool(num_threads_nifti_save)
    results = []

    cleaned_output_files = []
    for o in output_filenames:
        dr, f = os.path.split(o)
        if len(dr) > 0:
            maybe_mkdir_p(dr)
        if not f.endswith(".nii.gz"):
            f, _ = os.path.splitext(f)
            f = f + ".nii.gz"
        cleaned_output_files.append(join(dr, f))

    if not overwrite_existing:
        print("number of cases:", len(list_of_lists))
        # if save_npz=True then we should also check for missing npz files
        not_done_idx = [i for i, j in enumerate(cleaned_output_files) if (not isfile(j)) or (save_npz and not isfile(j[:-7] + '.npz'))]

        cleaned_output_files = [cleaned_output_files[i] for i in not_done_idx]
        list_of_lists = [list_of_lists[i] for i in not_done_idx]
        if segs_from_prev_stage is not None:
            segs_from_prev_stage = [segs_from_prev_stage[i] for i in not_done_idx]

        print("number of cases that still need to be predicted:", len(cleaned_output_files))

    print("emptying cuda cache")
    torch.cuda.empty_cache()

    print("loading parameters for folds,", folds)
    trainer, params = load_model_and_checkpoint_files(model, folds, mixed_precision=mixed_precision,
                                                      checkpoint_name=checkpoint_name)

    if segmentation_export_kwargs is None:
        if 'segmentation_export_params' in trainer.plans.keys():
            force_separate_z = trainer.plans['segmentation_export_params']['force_separate_z']
            interpolation_order = trainer.plans['segmentation_export_params']['interpolation_order']
            interpolation_order_z = trainer.plans['segmentation_export_params']['interpolation_order_z']
        else:
            force_separate_z = None
            interpolation_order = 1
            interpolation_order_z = 0
    else:
        force_separate_z = segmentation_export_kwargs['force_separate_z']
        interpolation_order = segmentation_export_kwargs['interpolation_order']
        interpolation_order_z = segmentation_export_kwargs['interpolation_order_z']

    print("starting preprocessing generator")
    preprocessing = preprocess_multithreaded(trainer, list_of_lists, cleaned_output_files, num_threads_preprocessing,
                                             segs_from_prev_stage)

    print("starting prediction...")
    all_output_files = []
    for preprocessed in preprocessing:
        output_filename, (d, dct) = preprocessed
        all_output_files.append(output_filename)
        if isinstance(d, str):
            data = np.load(d)
            os.remove(d)
            d = data

        print("predicting", output_filename)
        trainer.load_checkpoint_ram(params[0], False)
        softmax = trainer.predict_preprocessed_data_return_seg_and_softmax(
            d, do_mirroring=do_tta, mirror_axes=trainer.data_aug_params['mirror_axes'],
            use_sliding_window=True, step_size=step_size, use_gaussian=True, all_in_gpu=all_in_gpu,
            mixed_precision=mixed_precision)[1]

        if save_npz:
            npz_file = output_filename[:-7] + ".npz"
        else:
            npz_file = None

        if hasattr(trainer, 'regions_class_order'):
            region_class_order = trainer.regions_class_order
        else:
            region_class_order = None

        """There is a problem with python process communication that prevents us from communicating objects 
        larger than 2 GB between processes (basically when the length of the pickle string that will be sent is 
        communicated by the multiprocessing.Pipe object then the placeholder (I think) does not allow for long 
        enough strings (lol). This could be fixed by changing i to l (for long) but that would require manually 
        patching system python code. We circumvent that problem here by saving softmax_pred to a npy file that will 
        then be read (and finally deleted) by the Process. save_segmentation_nifti_from_softmax can take either 
        filename or np.ndarray and will handle this automatically"""
        if np.prod(softmax.shape) > (2e9 / 4 * 0.85):  # *0.85 just to be save, 4 because float32 is 4 bytes
            print(
                "This output is too large for python process-process communication. "
                "Saving output temporarily to disk")
            np.save(output_filename[:-7] + ".npy", softmax)
            softmax = output_filename[:-7] + ".npy"

        # 总是保存概率热图
        print("saving probability maps...")
        # save_probability_map(softmax, output_filename, dct, interpolation_order,
        #                    force_separate_z=force_separate_z,
        #                    interpolation_order_z=interpolation_order_z)
        save_segmentation_nifti_from_softmax(
            softmax,    # 形状 [C, Z, Y, X]
            output_filename,
            dct,        # properties 字典
            interpolation_order=1,  # 概率插值一般用 1，标签用 0
            region_class_order=None,
            None, None,
            np.float32
        )
        results.append(pool.starmap_async(save_segmentation_nifti_from_softmax,
                                        ((softmax, output_filename, dct, interpolation_order, region_class_order,
                                          None, None, npz_file, None, force_separate_z, interpolation_order_z),
                                         )))

    print("inference done. Now waiting for the segmentation export to finish...")
    _ = [i.get() for i in results]
    print("\nCleaning up temporary .npy files...")
    temp_npy_files = []

    # 遍历所有输出文件，找出在本轮预测中生成的 softmax 缓存
    for out_f in all_output_files:
        tmp_path = out_f[:-7] + ".npy"
        if os.path.isfile(tmp_path):
            temp_npy_files.append(tmp_path)

    # 删除这些临时文件
    deleted, failed = 0, 0
    for f in temp_npy_files:
        try:
            os.remove(f)
            deleted += 1
        except Exception:
            failed += 1
            print(f"Warning: failed to remove {f}")
            traceback.print_exc(limit=1)

    print(f"Cleanup complete: deleted {deleted} temp .npy file(s), {failed} failed.\n")

    # 清理内存缓存，防止后续 batchgenerators 报“worker not alive”
    gc.collect()
    # now apply postprocessing
    # first load the postprocessing properties if they are present. Else raise a well visible warning
    if not disable_postprocessing:
        results = []
        pp_file = join(model, "postprocessing.json")
        if isfile(pp_file):
            print("postprocessing...")
            shutil.copy(pp_file, os.path.dirname(output_filename))
            # for_which_classes stores for which of the classes everything but the largest connected component needs to be
            # removed
            for_which_classes, min_valid_obj_size = load_postprocessing(pp_file)
            results.append(pool.starmap_async(load_remove_save,
                                            zip(all_output_files, all_output_files,
                                                [for_which_classes] * len(all_output_files),
                                                [min_valid_obj_size] * len(all_output_files))))
            _ = [i.get() for i in results]
        else:
            print("WARNING! Cannot run postprocessing because the postprocessing file is missing. Make sure to run "
                  "consolidate_folds in the output folder of the model first!\nThe folder you need to run this in is "
                  "%s" % model)

    pool.close()
    pool.join()


def predict_cases_fast(model, list_of_lists, output_filenames, folds, num_threads_preprocessing,
                       num_threads_nifti_save, segs_from_prev_stage=None, do_tta=True, mixed_precision=True,
                       overwrite_existing=False,
                       all_in_gpu=False, step_size=0.5, checkpoint_name="model_final_checkpoint",
                       segmentation_export_kwargs: dict = None, disable_postprocessing: bool = False):
    assert len(list_of_lists) == len(output_filenames)
    if segs_from_prev_stage is not None: assert len(segs_from_prev_stage) == len(output_filenames)

    pool = Pool(num_threads_nifti_save)
    results = []

    cleaned_output_files = []
    for o in output_filenames:
        dr, f = os.path.split(o)
        if len(dr) > 0:
            maybe_mkdir_p(dr)
        if not f.endswith(".nii.gz"):
            f, _ = os.path.splitext(f)
            f = f + ".nii.gz"
        cleaned_output_files.append(join(dr, f))

    if not overwrite_existing:
        print("number of cases:", len(list_of_lists))
        not_done_idx = [i for i, j in enumerate(cleaned_output_files) if not isfile(j)]

        cleaned_output_files = [cleaned_output_files[i] for i in not_done_idx]
        list_of_lists = [list_of_lists[i] for i in not_done_idx]
        if segs_from_prev_stage is not None:
            segs_from_prev_stage = [segs_from_prev_stage[i] for i in not_done_idx]

        print("number of cases that still need to be predicted:", len(cleaned_output_files))

    print("emptying cuda cache")
    torch.cuda.empty_cache()

    print("loading parameters for folds,", folds)
    trainer, params = load_model_and_checkpoint_files(model, folds, mixed_precision=mixed_precision,
                                                      checkpoint_name=checkpoint_name)

    if segmentation_export_kwargs is None:
        if 'segmentation_export_params' in trainer.plans.keys():
            force_separate_z = trainer.plans['segmentation_export_params']['force_separate_z']
            interpolation_order = trainer.plans['segmentation_export_params']['interpolation_order']
            interpolation_order_z = trainer.plans['segmentation_export_params']['interpolation_order_z']
        else:
            force_separate_z = None
            interpolation_order = 1
            interpolation_order_z = 0
    else:
        force_separate_z = segmentation_export_kwargs['force_separate_z']
        interpolation_order = segmentation_export_kwargs['interpolation_order']
        interpolation_order_z = segmentation_export_kwargs['interpolation_order_z']

    print("starting preprocessing generator")
    preprocessing = preprocess_multithreaded(trainer, list_of_lists, cleaned_output_files, num_threads_preprocessing,
                                             segs_from_prev_stage)

    print("starting prediction...")
    for preprocessed in preprocessing:
        print("getting data from preprocessor")
        output_filename, (d, dct) = preprocessed
        print("got something")
        if isinstance(d, str):
            print("what I got is a string, so I need to load a file")
            data = np.load(d)
            os.remove(d)
            d = data

        # preallocate the output arrays
        # same dtype as the return value in predict_preprocessed_data_return_seg_and_softmax (saves time)
        softmax_aggr = None  # np.zeros((trainer.num_classes, *d.shape[1:]), dtype=np.float16)
        all_seg_outputs = np.zeros((len(params), *d.shape[1:]), dtype=int)
        print("predicting", output_filename)

        for i, p in enumerate(params):
            trainer.load_checkpoint_ram(p, False)

            res = trainer.predict_preprocessed_data_return_seg_and_softmax(d, do_mirroring=do_tta,
                                                                           mirror_axes=trainer.data_aug_params['mirror_axes'],
                                                                           use_sliding_window=True,
                                                                           step_size=step_size, use_gaussian=True,
                                                                           all_in_gpu=all_in_gpu,
                                                                           mixed_precision=mixed_precision)

            if len(params) > 1:
                # otherwise we dont need this and we can save ourselves the time it takes to copy that
                print("aggregating softmax")
                if softmax_aggr is None:
                    softmax_aggr = res[1]
                else:
                    softmax_aggr += res[1]
            all_seg_outputs[i] = res[0]

        print("obtaining segmentation map")
        if len(params) > 1:
            # we dont need to normalize the softmax by 1 / len(params) because this would not change the outcome of the argmax
            seg = softmax_aggr.argmax(0)
        else:
            seg = all_seg_outputs[0]

        print("applying transpose_backward")
        transpose_forward = trainer.plans.get('transpose_forward')
        if transpose_forward is not None:
            transpose_backward = trainer.plans.get('transpose_backward')
            seg = seg.transpose([i for i in transpose_backward])

        if hasattr(trainer, 'regions_class_order'):
            region_class_order = trainer.regions_class_order
        else:
            region_class_order = None
        assert region_class_order is None, "predict_cases_fast can only work with regular softmax predictions " \
                                           "and is therefore unable to handle trainer classes with region_class_order"

        print("initializing segmentation export")
        results.append(pool.starmap_async(save_segmentation_nifti,
                                          ((seg, output_filename, dct, interpolation_order, force_separate_z,
                                            interpolation_order_z),)
                                          ))
        print("done")

    print("inference done. Now waiting for the segmentation export to finish...")
    _ = [i.get() for i in results]
    # now apply postprocessing
    # first load the postprocessing properties if they are present. Else raise a well visible warning

    if not disable_postprocessing:
        results = []
        pp_file = join(model, "postprocessing.json")
        if isfile(pp_file):
            print("postprocessing...")
            shutil.copy(pp_file, os.path.dirname(output_filenames[0]))
            # for_which_classes stores for which of the classes everything but the largest connected component needs to be
            # removed
            for_which_classes, min_valid_obj_size = load_postprocessing(pp_file)
            results.append(pool.starmap_async(load_remove_save,
                                              zip(output_filenames, output_filenames,
                                                  [for_which_classes] * len(output_filenames),
                                                  [min_valid_obj_size] * len(output_filenames))))
            _ = [i.get() for i in results]
        else:
            print("WARNING! Cannot run postprocessing because the postprocessing file is missing. Make sure to run "
                  "consolidate_folds in the output folder of the model first!\nThe folder you need to run this in is "
                  "%s" % model)

    pool.close()
    pool.join()


def predict_cases_fastest(model, list_of_lists, output_filenames, folds, num_threads_preprocessing,
                          num_threads_nifti_save, segs_from_prev_stage=None, do_tta=True, mixed_precision=True,
                          overwrite_existing=False, all_in_gpu=False, step_size=0.5,
                          checkpoint_name="model_final_checkpoint", disable_postprocessing: bool = False):
    assert len(list_of_lists) == len(output_filenames)
    if segs_from_prev_stage is not None: assert len(segs_from_prev_stage) == len(output_filenames)

    pool = Pool(num_threads_nifti_save)
    results = []

    cleaned_output_files = []
    for o in output_filenames:
        dr, f = os.path.split(o)
        if len(dr) > 0:
            maybe_mkdir_p(dr)
        if not f.endswith(".nii.gz"):
            f, _ = os.path.splitext(f)
            f = f + ".nii.gz"
        cleaned_output_files.append(join(dr, f))

    if not overwrite_existing:
        print("number of cases:", len(list_of_lists))
        not_done_idx = [i for i, j in enumerate(cleaned_output_files) if not isfile(j)]

        cleaned_output_files = [cleaned_output_files[i] for i in not_done_idx]
        list_of_lists = [list_of_lists[i] for i in not_done_idx]
        if segs_from_prev_stage is not None:
            segs_from_prev_stage = [segs_from_prev_stage[i] for i in not_done_idx]

        print("number of cases that still need to be predicted:", len(cleaned_output_files))

    print("emptying cuda cache")
    torch.cuda.empty_cache()

    print("loading parameters for folds,", folds)
    trainer, params = load_model_and_checkpoint_files(model, folds, mixed_precision=mixed_precision,
                                                      checkpoint_name=checkpoint_name)

    print("starting preprocessing generator")
    preprocessing = preprocess_multithreaded(trainer, list_of_lists, cleaned_output_files, num_threads_preprocessing,
                                             segs_from_prev_stage)

    print("starting prediction...")
    for preprocessed in preprocessing:
        print("getting data from preprocessor")
        output_filename, (d, dct) = preprocessed
        print("got something")
        if isinstance(d, str):
            print("what I got is a string, so I need to load a file")
            data = np.load(d)
            os.remove(d)
            d = data

        # preallocate the output arrays
        # same dtype as the return value in predict_preprocessed_data_return_seg_and_softmax (saves time)
        all_softmax_outputs = np.zeros((len(params), trainer.num_classes, *d.shape[1:]), dtype=np.float16)
        all_seg_outputs = np.zeros((len(params), *d.shape[1:]), dtype=int)
        print("predicting", output_filename)

        for i, p in enumerate(params):
            trainer.load_checkpoint_ram(p, False)
            res = trainer.predict_preprocessed_data_return_seg_and_softmax(d, do_mirroring=do_tta,
                                                                           mirror_axes=trainer.data_aug_params['mirror_axes'],
                                                                           use_sliding_window=True,
                                                                           step_size=step_size, use_gaussian=True,
                                                                           all_in_gpu=all_in_gpu,
                                                                           mixed_precision=mixed_precision)
            if len(params) > 1:
                # otherwise we dont need this and we can save ourselves the time it takes to copy that
                all_softmax_outputs[i] = res[1]
            all_seg_outputs[i] = res[0]

        if hasattr(trainer, 'regions_class_order'):
            region_class_order = trainer.regions_class_order
        else:
            region_class_order = None
        assert region_class_order is None, "predict_cases_fastest can only work with regular softmax predictions " \
                                           "and is therefore unable to handle trainer classes with region_class_order"

        print("aggregating predictions")
        if len(params) > 1:
            softmax_mean = np.mean(all_softmax_outputs, 0)
            seg = softmax_mean.argmax(0)
        else:
            seg = all_seg_outputs[0]

        print("applying transpose_backward")
        transpose_forward = trainer.plans.get('transpose_forward')
        if transpose_forward is not None:
            transpose_backward = trainer.plans.get('transpose_backward')
            seg = seg.transpose([i for i in transpose_backward])

        print("initializing segmentation export")
        results.append(pool.starmap_async(save_segmentation_nifti,
                                          ((seg, output_filename, dct, 0, None),)
                                          ))
        print("done")

    print("inference done. Now waiting for the segmentation export to finish...")
    _ = [i.get() for i in results]
    # now apply postprocessing
    # first load the postprocessing properties if they are present. Else raise a well visible warning
    if not disable_postprocessing:
        results = []
        pp_file = join(model, "postprocessing.json")
        if isfile(pp_file):
            print("postprocessing...")
            shutil.copy(pp_file, os.path.dirname(output_filenames[0]))
            # for_which_classes stores for which of the classes everything but the largest connected component needs to be
            # removed
            for_which_classes, min_valid_obj_size = load_postprocessing(pp_file)
            results.append(pool.starmap_async(load_remove_save,
                                              zip(output_filenames, output_filenames,
                                                  [for_which_classes] * len(output_filenames),
                                                  [min_valid_obj_size] * len(output_filenames))))
            _ = [i.get() for i in results]
        else:
            print("WARNING! Cannot run postprocessing because the postprocessing file is missing. Make sure to run "
                  "consolidate_folds in the output folder of the model first!\nThe folder you need to run this in is "
                  "%s" % model)

    pool.close()
    pool.join()


def check_input_folder_and_return_caseIDs(input_folder, expected_num_modalities):
    """
    检查输入文件夹并返回病例ID
    :param input_folder: 输入文件夹路径
    :param expected_num_modalities: 期望的模态数量，如果为None则从plans文件中读取
    :return: 病例ID列表
    """
    # 首先检查输入文件夹是否存在
    if not isdir(input_folder):
        raise RuntimeError(f"Input folder {input_folder} does not exist!")

    if expected_num_modalities is None:
        # 如果expected_num_modalities为None，则从plans文件中读取
        plans_file = join(input_folder, "plans.pkl")
        if isfile(plans_file):
            plans = load_pickle(plans_file)
            expected_num_modalities = len(plans['dataset_properties']['modalities'].keys())
        else:
            # 如果找不到plans文件，则默认为1个模态
            expected_num_modalities = 1
            print("Warning: Could not find plans.pkl, assuming 1 modality")

    print("This model expects %d input modalities for each image" % expected_num_modalities)
    files = subfiles(input_folder, suffix=".nii.gz", join=False, sort=True)

    if len(files) == 0:
        raise RuntimeError(f"No .nii.gz files found in {input_folder}. Please make sure your input files are in the correct format.")

    # 尝试不同的文件命名格式
    case_ids = []
    for f in files:
        # 尝试标准格式：CASEID_XXXX.nii.gz
        if f.endswith("_0000.nii.gz"):
            case_id = f[:-12]
            case_ids.append(case_id)
        # 尝试其他格式：CASEID.nii.gz
        elif f.endswith(".nii.gz"):
            case_id = f[:-7]
            case_ids.append(case_id)

    if len(case_ids) == 0:
        print("\nNo valid case IDs found in the input folder.")
        print("Current files in folder:")
        for f in files:
            print(f)
        print("\nExpected file formats:")
        print("1. CASEID_0000.nii.gz (standard format)")
        print("2. CASEID.nii.gz (simple format)")
        raise RuntimeError("No valid case IDs found in input folder")

    case_ids = np.unique(case_ids)
    print("Found %d unique case ids, here are some examples:" % len(case_ids),
          np.random.choice(case_ids, min(len(case_ids), 10)))

    # 检查每个病例的所有模态
    missing = []
    for case_id in case_ids:
        if expected_num_modalities == 1:
            # 对于单模态情况，检查是否有CASEID_0000.nii.gz或CASEID.nii.gz
            if not (isfile(join(input_folder, case_id + "_0000.nii.gz")) or 
                   isfile(join(input_folder, case_id + ".nii.gz"))):
                missing.append(case_id + "_0000.nii.gz")
        else:
            # 对于多模态情况，检查所有模态
            for n in range(expected_num_modalities):
                expected_file = case_id + "_%04.0d.nii.gz" % n
                if not isfile(join(input_folder, expected_file)):
                    missing.append(expected_file)

    if len(missing) > 0:
        print("\nSome files are missing:")
        print("Missing files:")
        for m in missing:
            print(m)
        print("\nPlease make sure:")
        print("1. All your input files are in .nii.gz format")
        print("2. For single modality:")
        print("   - Use CASEID_0000.nii.gz or CASEID.nii.gz format")
        print("3. For multiple modalities:")
        print("   - Use CASEID_0000.nii.gz, CASEID_0001.nii.gz, etc.")
        print(f"4. The input folder {input_folder} contains all required files")
        raise RuntimeError("missing files in input_folder")

    return case_ids


def predict_from_folder(model: str, input_folder: str, output_folder: str, folds: Union[Tuple[int], List[int]],
                        save_npz: bool, num_threads_preprocessing: int, num_threads_nifti_save: int,
                        lowres_segmentations: Union[str, None],
                        part_id: int, num_parts: int, tta: bool, mixed_precision: bool = True,
                        overwrite_existing: bool = True, mode: str = 'normal', overwrite_all_in_gpu: bool = None,
                        step_size: float = 0.5, checkpoint_name: str = "model_final_checkpoint",
                        segmentation_export_kwargs: dict = None, disable_postprocessing: bool = False):
    """
    :param model: 模型文件夹路径
    :param input_folder: 输入文件夹路径
    :param output_folder: 输出文件夹路径
    :param folds: 使用的模型折数
    :param save_npz: 是否保存npz文件
    :param num_threads_preprocessing: 预处理线程数
    :param num_threads_nifti_save: 保存nifti文件的线程数
    :param lowres_segmentations: 低分辨率分割结果路径
    :param part_id: 部分ID
    :param num_parts: 部分数量
    :param tta: 是否使用测试时增强
    :param mixed_precision: 是否使用混合精度
    :param overwrite_existing: 是否覆盖已存在的文件
    :param mode: 预测模式
    :param overwrite_all_in_gpu: 是否全部在GPU中处理
    :param step_size: 滑动窗口步长
    :param checkpoint_name: 检查点名称
    :param segmentation_export_kwargs: 分割导出参数
    :param disable_postprocessing: 是否禁用后处理
    """
    if isinstance(folds, str):
        if folds == "all":
            folds = (0, 1, 2, 3, 4)
        else:
            folds = [int(i) for i in folds.split(",")]
    elif isinstance(folds, tuple):
        folds = list(folds)
    assert isinstance(folds, list), "folds must be either a list or string"
    maybe_mkdir_p(output_folder)

    if lowres_segmentations is not None:
        assert isdir(lowres_segmentations), "if lowres_segmentations is not None then it must point to a directory"
        lowres_segmentations = [join(lowres_segmentations, i) for i in subfiles(lowres_segmentations, join=False, suffix=".nii.gz")]

    if part_id is not None:
        assert num_parts is not None, "if part_id is not None then num_parts must not be None"
        assert part_id < num_parts, "part_id must be smaller than num_parts"
        assert part_id >= 0, "part_id must be >= 0"

    output_files = []
    input_files = []
    if lowres_segmentations is not None:
        assert len(lowres_segmentations) == len(input_files), "if lowres_segmentations is not None then it must have the same length as input_files"

    if mode == "normal":
        expected_num_modalities = None
    elif mode == "fast":
        expected_num_modalities = 1
    else:
        raise ValueError("unknown mode, must be normal or fast")

    # check input folder integrity
    case_ids = check_input_folder_and_return_caseIDs(input_folder, expected_num_modalities)
    output_files = [join(output_folder, i + ".nii.gz") for i in case_ids]
    
    # 修改输入文件的处理方式
    input_files = []
    for case_id in case_ids:
        case_files = []
        # 首先检查标准格式的文件
        for n in range(expected_num_modalities if expected_num_modalities is not None else 1):
            expected_file = case_id + "_%04.0d.nii.gz" % n
            if isfile(join(input_folder, expected_file)):
                case_files.append(join(input_folder, expected_file))
        
        # 如果没有找到标准格式的文件，检查简单格式
        if len(case_files) == 0:
            simple_file = case_id + ".nii.gz"
            if isfile(join(input_folder, simple_file)):
                case_files.append(join(input_folder, simple_file))
        
        if len(case_files) > 0:
            input_files.append(case_files)
        else:
            print(f"Warning: No input files found for case {case_id}")

    if len(input_files) == 0:
        raise RuntimeError("No valid input files found in the input folder")

    if part_id is not None:
        input_files = input_files[part_id::num_parts]
        output_files = output_files[part_id::num_parts]
        if lowres_segmentations is not None:
            lowres_segmentations = lowres_segmentations[part_id::num_parts]

    if mode == "normal":
        if overwrite_all_in_gpu is None:
            all_in_gpu = False
        else:
            all_in_gpu = overwrite_all_in_gpu

        return predict_cases(model, input_files, output_files, folds, save_npz, num_threads_preprocessing,
                            num_threads_nifti_save, lowres_segmentations, tta, mixed_precision,
                            overwrite_existing, all_in_gpu, step_size, checkpoint_name,
                            segmentation_export_kwargs, disable_postprocessing)

    elif mode == "fast":
        if overwrite_all_in_gpu is None:
            all_in_gpu = False
        else:
            all_in_gpu = overwrite_all_in_gpu

        assert save_npz is False, "npz is not supported with fast mode"
        assert num_threads_nifti_save == 1, "num_threads_nifti_save must be 1 with fast mode"
        return predict_cases_fast(model, input_files, output_files, folds, num_threads_preprocessing,
                                 num_threads_nifti_save, lowres_segmentations, tta, mixed_precision,
                                 overwrite_existing, all_in_gpu, step_size, checkpoint_name,
                                 segmentation_export_kwargs, disable_postprocessing)
    else:
        raise ValueError("unknown mode, must be normal or fast")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", '--input_folder', help="Must contain all modalities for each patient in the correct"
                                                     " order (same as training). Files must be named "
                                                     "CASENAME_XXXX.nii.gz where XXXX is the modality "
                                                     "identifier (0000, 0001, etc)", required=True)
    parser.add_argument('-o', "--output_folder", required=True, help="folder for saving predictions")
    parser.add_argument('-m', '--model_output_folder', required=True,
                        help='model output folder. Will automatically discover the folds '
                             'that were '
                             'run and use those as an ensemble')
    parser.add_argument('-f', '--folds', nargs='+', default='None',
                        help='folds to use for prediction. Default is None which means that folds will be detected '
                             'automatically in the model output folder')
    parser.add_argument('-z', '--save_npz', required=False, action='store_true', help="use this if you want to ensemble these predictions with those of other models. Softmax probabilities will be saved as compressed "
                                          "numpy arrays in output_folder and can be merged between output_folders with "
                                          "merge_predictions.py")
    parser.add_argument('-l', '--lowres_segmentations', required=False, default='None', help="if model is the highres "
                                                                        "stage of the cascade then you can use this folder to provide "
                                                                        "predictions from the low resolution 3D U-Net. If this is left at default, "
                                                                        "predictions will be generated only when the highres U-Net was "
                                                                        "predicting them")
    parser.add_argument("--part_id", type=int, required=False, default=None, help="Used to parallelize the prediction of "
                                                                        "the folder over several GPUs. If you want to use n GPUs, "
                                                                        "run this command n times with --part_id=0, ... n-1 and "
                                                                        "--num_parts=n (each with a different "
                                                                        "GPU (for example via "
                                                                        "CUDA_VISIBLE_DEVICES=X)")
    parser.add_argument("--num_parts", type=int, required=False, default=None, help="Used to parallelize the prediction of "
                                                                        "the folder over several GPUs. If you want to use n GPUs, "
                                                                        "run this command n times with --part_id=0, ... n-1 and "
                                                                        "--num_parts=n (each with a different "
                                                                        "GPU (for example via "
                                                                        "CUDA_VISIBLE_DEVICES=X)")
    parser.add_argument("--num_threads_preprocessing", required=False, default=6, type=int, help="Determines many background processes will be used for data preprocessing. Reduce this if you "
                                                                    "run into out of memory (RAM) problems. Default: 6")
    parser.add_argument("--num_threads_nifti_save", required=False, default=2, type=int, help="Determines many background processes will be used for saving the predicted niftis. "
                                                                    "Reduce this if you run into out of memory (RAM) problems. Default: 2")
    parser.add_argument("--tta", required=False, type=int, default=1, help="Set to 0 to disable test time data augmentation via mirroring. "
                                                                    "Typical value is 1 (default), meaning that mirroring is performed.")
    parser.add_argument("--overwrite_existing", required=False, type=int, default=1, help="Set this to 0 if you need to resume a previous prediction. Default: 1 "
                                                                    "(1 = overwrite)")
    parser.add_argument("--mode", type=str, default='normal', required=False, help="Hands off!")
    parser.add_argument("--all_in_gpu", type=str, default='None', required=False, help="can be None, False or True. "
                                                                    "Do not touch.")
    parser.add_argument('--step_size', type=float, default=0.5, required=False, help="don't touch")
    # parser.add_argument('--interp_order', required=False, default=3, type=int,
    #                     help="order of interpolation for segmentations, has no effect in mode=normal. Do not touch this.")
    # parser.add_argument('--interp_order_z', required=False, default=0, type=int,
    #                     help="order of interpolation along z if z is resampled separately. Do not touch this.")
    # parser.add_argument('--force_separate_z', required=False, default="None", type=str,
    #                     help="force_separate_z resampling. Can be None, True or False. Has no effect in mode=normal. "
    #                          "Do not touch this.")
    parser.add_argument('--disable_postprocessing', required=False, default=False, action='store_true',
                        help="Set this flag to disable postprocessing (removal of small connected components, hole filling, "
                             "foreground classes, etc.)")
    parser.add_argument('--save_probability_maps', required=False, default=False, action='store_true',
                        help="Set this flag to save probability maps for each class")
    args = parser.parse_args()
    folds = args.folds
    if folds == 'None':
        folds = None
    elif folds == "all":
        folds = (0, 1, 2, 3, 4)
    else:
        folds = tuple([int(i) for i in folds])
    assert args.output_folder.endswith('.nii.gz'), "output folder must be a .nii.gz file"
    maybe_mkdir_p(os.path.dirname(args.output_folder))
    predict_from_folder(args.model_output_folder, args.input_folder, args.output_folder, folds, args.save_npz,
                        args.num_threads_preprocessing, args.num_threads_nifti_save, args.lowres_segmentations,
                        args.part_id, args.num_parts, not args.tta == 0, args.all_in_gpu == 'True',
                        args.overwrite_existing == 1, args.mode, args.all_in_gpu == 'None', args.step_size,
                        checkpoint_name="model_final_checkpoint", disable_postprocessing=args.disable_postprocessing,
                        save_probability_maps=args.save_probability_maps)
