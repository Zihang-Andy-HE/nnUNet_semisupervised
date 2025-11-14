#!/bin/bash

# 源路径（包含需要复制的文件）
SOURCE="/public/home/shenninggroup/zhhe/mri/OriginalData/56_metastasis_nii_output"
# /public/home/shenninggroup/zhhe/mri/OriginalData/103例GBM及图像_nii_output
# /public/home/shenninggroup/zhhe/mri/OriginalData/73例WHOIII及图像_nii_output
# /public/home/shenninggroup/zhhe/mri/OriginalData/106例淋巴瘤_nii_output
# /public/home/shenninggroup/zhhe/mri/OriginalData/56_metastasis_nii_output

# 目标路径（nnUNet输入目录）
DEST="/public/home/shenninggroup/zhhe/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/nnUNet_raw_data/Task001_BrainTumour/imagesTs"

# 创建目标目录（如果不存在）
mkdir -p "$DEST"

# 遍历源目录下的所有文件
for file in "$SOURCE"/*; do
    if [ -f "$file" ]; then  # 仅处理文件（跳过目录）
        # 提取文件名（不含路径）
        filename=$(basename "$file")
        
        # 分割基础名和扩展名（兼容无扩展名的情况）
        if [[ "$filename" == *.* ]]; then
            base="${filename%%.*}"     # 主文件名（第一个点前的部分）
            ext="${filename#*.}"       # 扩展名（第一个点后的部分）
            new_name="${base}_0000.${ext}"
        else
            new_name="${filename}_0000"  # 无扩展名的文件
        fi
        
        # 复制并重命名
        cp "$file" "$DEST/$new_name"
    fi
done