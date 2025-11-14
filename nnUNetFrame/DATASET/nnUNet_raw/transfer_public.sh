#!/bin/bash

# 定义源目录和目标目录
src="/public/home/shenninggroup/zhhe/mri/PublicData/BraTS2021_Training_Data"
dst="/public/home/shenninggroup/zhhe/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/nnUNet_raw_data/Task001_BrainTumour/imagesTs"

# 遍历源目录下所有符合 BraTS2021_00??? 格式的子文件夹
for dir in "$src"/BraTS2021_00???; do
    # 取得文件夹名（例如 BraTS2021_00000）
    folder=$(basename "$dir")
    
    # 提取数字部分，并转换为十进制数（注意防止前导0被当作八进制）
    num=${folder#BraTS2021_}
    num_dec=$((10#$num))
    
    # 只处理数字小于等于 99 的文件夹
    # if [ $num_dec -le 99 ]; then
    if [[ $num_dec -ge 800 && $num_dec -le 900 ]]; then
        # 构造源文件路径，假设文件名格式为：<folder>_t1ce.nii.gz
        src_file="${dir}/${folder}_t1ce.nii.gz"
        
        # 判断源文件是否存在
        if [ -f "$src_file" ]; then
            # 构造目标文件名，将 _t1ce 替换为 _0000
            dst_file="${dst}/${folder}_0000.nii.gz"
            
            # 执行复制并重命名
            cp "$src_file" "$dst_file"
            echo "Copied: $src_file --> $dst_file"
        else
            echo "Source file not found: $src_file"
        fi
    fi
done
