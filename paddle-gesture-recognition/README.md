# Gesture Recognition (PaddlePaddle · Improved LeNet)

一个轻量手势图像分类项目：基于 PaddlePaddle 实现改进版 LeNet，在自定义手势数据集上训练并进行单图推理展示。  
A lightweight gesture image classification project: an Improved LeNet implemented with PaddlePaddle, trained on a custom gesture dataset with a simple single-image inference demo.

- Train: `python Train.py` (auto-generates `train_data.list` / `test_data.list`, saves best weights)
- Inference: `python gestureRecongnition.py` (loads `MyLeNet.pdparams` and predicts `test/1.jpg`)
- Dataset is NOT included in this repo (see “Dataset” section).

## Dataset
Place your dataset as `./Dataset/<class_id>/*.jpg`, then run training.

## Notes
This repo focuses on reproducibility + clean structure (ignore datasets/weights by default).
