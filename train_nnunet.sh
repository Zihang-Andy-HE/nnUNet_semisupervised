#!/bin/bash
#SBATCH --job-name=MRI
#SBATCH -o log.o.%j
#SBATCH -e log.e.%j
# SBATCH --nodes=1
# SBATCH --ntasks-per-node 1
# SBATCH -c 1
# SBATCH -p cu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1

cd /public/home/shenninggroup/zhhe/anaconda3/bin
source activate base
conda activate mri
cd /public/home/shenninggroup/zhhe/mri
# which nnUNet_train
# python -c "import nnunet, os; print(os.path.join(os.path.dirname(nnunet.__file__), 'run', 'run_training.py'))"
# /public/home/shenninggroup/zhhe/nnUNet/nnunet/run/run_training.py
for fold in {0..4}
do
    CUDA_VISIBLE_DEVICES=0 nnUNet_train 3d_fullres nnUNetTrainerV2 1 $fold  # 指定GPU 0
done
