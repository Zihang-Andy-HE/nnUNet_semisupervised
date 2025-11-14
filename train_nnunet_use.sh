for file in /public/home/shenninggroup/zhhe/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/nnUNet_raw_data/Task001_BrainTumour/imagesTs/*002.nii.gz; do
    mv "$file" "${file/002.nii.gz/000.nii.gz}"
done