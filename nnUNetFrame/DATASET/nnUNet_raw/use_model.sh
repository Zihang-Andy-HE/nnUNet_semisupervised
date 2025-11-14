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

CUDA_VISIBLE_DEVICES=0 nnUNet_predict -i /public/home/shenninggroup/zhhe/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/nnUNet_raw_data/Task001_BrainTumour/imagesTs -o /public/home/shenninggroup/zhhe/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/nnUNet_raw_data/Task001_BrainTumour/inferTs -t 1 -m 3d_fullres -f 0 -tr nnUNetTrainerV2
