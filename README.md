# 3D U-Net Convolution Neural Network

[[Update August 2023 - data loading is now 10x faster!](doc/Changes.md)]

* [Tutorials](#tutorials)
* [Introduction](#introduction)
* [Quick Start Guide](#quickstart)
  * [Installation](#installation)
  * [Example](#brats2020)
* [Documentation](#documentation)
* [Citation](#citation)


## Tutorials <a name="tutorials"></a>
### [Brain Tumor Segmentation (BraTS 2020)](examples/brats2020)
[![Tumor Segmentation Example](doc/viz/tumor_segmentation_illusatration.gif)](examples/brats2020)

## Introduction <a name="introduction"></a>
We designed 3DUnetCNN to make it easy to apply and control the training and application of various deep learning models to medical imaging data.
The links above give examples/tutorials for how to use this project with data from various MICCAI challenges.


## Quick Start Guide <a name="quickstart"></a>
How to train a UNet on your own data.

### Installation <a name="installation"></a>
1. Clone the repository:<br />
```git clone https://github.com/ellisdg/3DUnetCNN.git``` <br /><br />

2. Install the required dependencies<sup>*</sup>:<br />
```pip install -r 3DUnetCNN/requirements.txt``` 

<sup>*</sup>It is highly recommended that an Anaconda environment or a virtual environment is used to 
manage dependcies and avoid conflicts with existing packages.

### Create configuration file and run training <a name="brats2020"></a>
See the [Brats 2020 example](https://github.com/ellisdg/3DUnetCNN/tree/master/examples/brats2020) for a description on how to create a configuration and train a model.


## Documentation <a name="documentation"></a>
* [Configuration Guide](doc/Configuration.md)
* [Frequently Asked Questions](doc/FAQ.md)

### Still have questions? <a name="questions"></a>
Once you have reviewed the documentation, feel free to raise an issue on GitHub, or email me at david.ellis@unmc.edu.

## Citation <a name="citation"></a>
Ellis D.G., Aizenberg M.R. (2021) Trialing U-Net Training Modifications for Segmenting Gliomas Using Open Source Deep Learning Framework. In: Crimi A., Bakas S. (eds) Brainlesion: Glioma, Multiple Sclerosis, Stroke and Traumatic Brain Injuries. BrainLes 2020. Lecture Notes in Computer Science, vol 12659. Springer, Cham. https://doi.org/10.1007/978-3-030-72087-2_4

### Additional Citations
Ellis D.G., Aizenberg M.R. (2020) Deep Learning Using Augmentation via Registration: 1st Place Solution to the AutoImplant 2020 Challenge. In: Li J., Egger J. (eds) Towards the Automatization of Cranial Implant Design in Cranioplasty. AutoImplant 2020. Lecture Notes in Computer Science, vol 12439. Springer, Cham. https://doi.org/10.1007/978-3-030-64327-0_6

Ellis, D.G. and M.R. Aizenberg, Structural brain imaging predicts individual-level task activation maps using deep learning. bioRxiv, 2020: https://doi.org/10.1101/2020.10.05.306951

---
## 2025.11.26 LXT 将该3D UNet工程应用于肾脏分割大作业

## 安装依赖包：

在3DUnetCNN文件夹中右键-打开终端，输入
```
pip install -r requirements.txt
```

## 训练前准备：

修改 create_config_lowmem.ipynb 内容，根据笔记本显卡性能及需求调整训练参数及网络结构。完成后运行，会生成 train_KidneySegmentation_config.json 配置文件

## 训练：
在3DUnetCNN文件夹中右键-打开终端，依次输入
```
$env:PYTHONPATH = "$(Get-Location);$env:PYTHONPATH"
```

```
python unet3d\scripts\train.py --config_filename train_KidneySegmentation_config.json --nthreads 5 --ngpus 1 
```
其中`--nthreads`根据显卡性能修改，越大训练速度越快，但过大可能爆显存

训练过程中模型参数和checkpoint会保存在 train_KidneySegmentation_config 中，lxt在工程中加入了checkpoint，每20 batch会保存依次，可以随时`Ctrl`+`C`中断训练，再次进行训练时会接着上次的参数继续，避免一次训练太久而无法中断。

若调参之后要重新训练，将train_KidneySegmentation_config 文件夹删除，重新执行上述操作即可

## 预测：
输入
```
python unet3d/scripts/predict.py --config_filename train_KidneySegmentation_config.json --output_directory ./fold1_predictions\ --model_filename train_KidneySegmentation_config\fold1\model_best.pth --ngpus 1 --nthreads 10 --group validation --activation softmax
```

输出结果会保存在 fold1_predictions 文件夹中，里面的文件格式是不对的，标签存在了图像的第四维通道中。为了将输出转化为指定格式，打开 process_output.ipynb 脚本并运行，最终输出结果保存在 processed_predictions 文件夹中