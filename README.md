# Color Fixer (黑白 -> 彩色)

这是一个使用 PyTorch 的简单图像上色示例项目，包含训练与推理脚本以及若干实用工具。

## 结果
- test_data文件夹下是作业中待恢复的灰度图
- results_resized文件夹下是恢复的RGB结果


## 主要文件
- `dataset.py`：读取 RGB 图像并生成灰度输入 + RGB 目标。
- `model.py`：ResNet 编码器 + UNet 解码器组合（`BasicColorizationNet`）。
- `train.py`：训练脚本。
- `infer.py`：单张图像推理（支持 DataParallel 保存的 checkpoint）。
- `batch_colorize.py`：批量推理脚本，会将输出缩放回原始输入尺寸。
- `postprocess_boost.py`：对结果图片提高饱和度与对比度的后处理脚本。

## 仓库结构
```
batch_colorize.py        # 批量推理
infer.py                 # 单张推理
postprocess_boost.py     # 结果后处理（饱和度/对比度增强）
model.py                 # 模型定义（ResNet+UNet）
dataset.py               # 数据集与预处理
train.py                 # 训练脚本
requirements.txt         # Python 依赖
checkpoints/             # 存放训练生成的 checkpoint
data/                    # 训练用数据（例如 coco/train2017, val2017）
test_data/               # 小批量用于测试/示例的灰度图片
results/                 # 推理产生的默认输出目录
results_boosted/         # 后处理后的输出
results_resized/         # 保持原始尺寸的推理输出
README.md                # 本文件
```

## 推荐环境（Conda, GPU）
在仓库根目录运行：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -n color_fixer python=3.10 -y
conda activate color_fixer
```

安装 PyTorch（CUDA 11.8，GPU）：

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y
```

如果遇到与 conda 包相关的符号错误（如 iJIT_NotifyEvent），可以删除 conda 的 pytorch 并用官方 wheel 通过 pip 安装：

```bash
conda activate color_fixer
conda remove -y pytorch torchvision torchaudio pytorch-cuda || true
python -m pip install --upgrade pip setuptools wheel
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision torchaudio --upgrade
```

安装其余依赖：

```bash
pip install -r requirements.txt
```

## 快速运行

单张图片推理（GPU）：

```bash
python infer.py --checkpoint checkpoints/colorizer.pth --input test_data/animal_gray.png --output results/animal_colorized.png --device cuda
```

批量推理（会把输出缩放回输入原始尺寸）：

```bash
python batch_colorize.py --test-folder test_data --output-folder results --checkpoint checkpoints/colorizer.pth --image-size 256 --device cuda
```

对已有结果批量增强饱和度与对比度（后处理）：

```bash
python postprocess_boost.py --in-folder results --out-folder results_boosted --saturation 1.6 --contrast 1.15
```

## 已做的改动与注意点
- `infer.py` / `batch_colorize.py`：加载 checkpoint 时会自动识别并处理 `module.` 前缀（兼容 `DataParallel` 保存的 checkpoint），并支持 checkpoint 字典包含 `state_dict` 字段。
- 输出会在保存前缩放回原始输入尺寸（保持宽高一致）。如果你不想缩放，可以在这两个脚本中修改相关逻辑。
- 模型使用 Sigmoid 将像素值限制在 [0,1]；如果输出显得“扁平”（颜色不够鲜艳），建议：预测 Lab 空间的 ab 通道、使用感知损失或 GAN、或在训练时加入颜色多样性的损失。

## 训练提示
- 准备数据：

```
data/coco/train2017/*.jpg
data/coco/val2017/*.jpg
```

示例训练命令：

```bash
python train.py --data-dir data --epochs 20 --batch-size 16 --checkpoint checkpoints/colorizer.pth
```


## 未来展望

以下是对本项目后续改进与研究方向的建议，按实现难度与收益排序，供后续迭代参考：

- 输出改为 Lab 空间的 ab 通道预测：用输入灰度作为 L 通道，预测 ab 能更好地分离亮度与色度，从而提升色彩表现。
- 引入感知损失与对抗训练：在 L1/L2 基础上加入 VGG 感知损失或使用 PatchGAN，可增强细节与色彩真实感。
- 预测色彩分布而非单值回归：将色彩建模为分类/多模态分布（或使用温度采样）以避免“回归到均值”的问题。
- 数据增强与色彩增强策略：加入色温、饱和度随机变换和色彩抖动以提升泛化。
- 评价指标与主观评估：除了 L1/L2 损失，引入 LPIPS、FID，以及人工主观评估流程以更全面衡量效果。
- 模型轻量化与加速：为部署优化，可尝试剪枝、量化或导出为 ONNX/TorchScript，以便在移动端或边缘设备运行。
- 交互式与用户可控上色：在推理时提供颜色提示（点、区域或参考图像）或可调参数（色温/饱和度/温度），提升实用性。
- 集成色彩迁移模块：结合参考图像的颜色统计进行后处理，或把色彩迁移作为辅助分支以提升一致性。


## 网络构建思路与心路历程

- 目标与约束：目标是做一个易于训练且在 CPU/GPU 上都能跑通的基线上色网络，代码需简单可读，便于做后续改进和实验。

- 架构选择：采纳了 ResNet-34 作为 encoder（理由：拟合能力强、预训练权重可用），并在 decoder 端使用类似 UNet 的上采样 + 跳跃连接来恢复空间细节。Encoder 使用 ResNet 的 layer1-layer4 提取多尺度特征，decoder 依次上采样并与对应 encoder 特征拼接以增强细节还原能力。

- 输入与输出处理：训练时从彩色图像生成灰度输入（按 0.299/0.587/0.114 权重合成），模型输入为单通道灰度，输出直接预测 3 通道 RGB（通过 Sigmoid 限制到 [0,1]）。这种设计简单直观，但有已知缺点：像素级回归倾向于“回归到均值”，导致颜色偏平。

- 关于预训练与第一层修改：若使用 ImageNet 预训练权重，需要把 ResNet 的第一层卷积从 3->64 改为 1->64（保留 bn1/relu），并在加载权重时只复制与形状匹配的参数或使用 `pretrained` 标志仅加载不依赖首层的参数。

- 损失与训练：当前使用 L1 损失（简单、稳定），训练中可快速收敛但不鼓励高饱和度或多样的颜色猜测。为获得更生动的颜色，可以尝试感知损失（VGG feature loss）、分类式色彩分布预测、或引入 GAN 对抗训练。

- 工程细节与鲁棒性：
	- 支持 `DataParallel` 保存的 checkpoint（自动去除 `module.` 前缀）。
	- 推理时保留原图尺寸（先统一到训练尺寸做推理，保存时再 resize 回原始尺寸）。

- 实验教训（实践心得）：
	- 直接回归 RGB 是最简单的入门方案，但色彩表现受限；若想更好结果，应把问题分解（亮度 L 与色度 ab），在 Lab 空间上预测 ab，可显著减少亮度与色彩的冲突。
	- 训练数据的色彩多样性直接影响结果：数据集颜色单一或预处理不当会导致模型学到保守的颜色策略。
	- 采样与评价：客观损失（L1/L2）不一定反映主观色彩质量，建议在实验中同时引入主观评估或使用 FID/LPIPS 等感知相似性指标。

- 后续方向（可选实现）：
	1. 将输出改为 Lab 的 ab 通道，L 通道直接使用输入灰度，这通常能明显改善视觉效果。  
	2. 使用感知损失 + 色彩分类置信度分支，或用轻量级 GAN（PatchGAN）提升色彩逼真度。  
	3. 在数据加载阶段加入颜色抖动、随机色温变换以增强泛化。  
	4. 在推理时提供可调参数（温度、饱和度放大），方便对单张图像进行快速微调。





