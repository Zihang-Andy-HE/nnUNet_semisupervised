import os
import json

imagesTr_path = "/public/home/shenninggroup/zhhe/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/nnUNet_raw_data/Task001_BrainTumour/imagesTr"
labelsTr_path = "/public/home/shenninggroup/zhhe/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/nnUNet_raw_data/Task001_BrainTumour/labelsTr"
imagesTs_path = "/public/home/shenninggroup/zhhe/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/nnUNet_raw_data/Task001_BrainTumour/imagesTs"

training_list = []
for filename in os.listdir(imagesTr_path):
    if filename.endswith(".nii.gz"):
        # 假设标签文件与图像文件同名且在 labelsTr 文件夹中
        training_list.append({
            "image": os.path.join(filename),
            "label": os.path.join(filename)
        })


test_list = []
for filename in os.listdir(imagesTs_path):
    if filename.endswith(".nii.gz"):
        test_list.append({
            "image": os.path.join(filename)
        })

dataset = {
    "name": "BRATS",
    "description": "Gliomas segmentation tumour and oedema in on brain images",
    "reference": "https://www.med.upenn.edu/sbia/brats2017.html",
    "licence": "CC-BY-SA 4.0",
    "release": "2.0 04/05/2018",
    "tensorImageSize": "4D",
    "modality": {"2": "T1ce"},
    "labels": {
        "0": "background",
        "1": "edema",
        "2": "non-enhancing tumor",
        "3": "enhancing tumour"
    },
    "numTraining": len(training_list),
    "numTest": len(test_list),
    "training": training_list,
    "test": test_list   
}

with open("/public/home/shenninggroup/zhhe/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/nnUNet_raw_data/Task01_BrainTumour/new_dataset.json", "w") as f:
    json.dump(dataset, f, indent=4)
