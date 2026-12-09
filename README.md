# 基于 PyTorch 的 Fashion-MNIST 服装图像分类：MLP vs CNN vs 改进 CNN

## 研究问题
在同一数据集、同一训练协议下，全连接网络（MLP）、普通卷积网络（CNN）与加入 BatchNorm、Dropout 和数据增强的改进 CNN，在服装图像分类上的精度、泛化与易混淆类别上有何差异？各改进手段的贡献如何？

## 方法
- **MLP 基线**：784→256→128→10，无卷积、无 BN/Dropout。
- **SimpleCNN**：Conv(32)→Pool→Conv(64)→Pool→FC128→10，无 BN/Dropout，无数据增强。
- **ImprovedCNN**：在 SimpleCNN 基础上加 BatchNorm + Dropout(0.5)，训练时数据增强（RandomHorizontalFlip + RandomRotation(10°) + RandomCrop(28, padding=4)）。因此 Improved vs Simple 的差距是三项改进的**联合效果**，本实验未做逐项拆分消融，结论不夸大到单项归因。

## 数据集
Fashion-MNIST（Zalando Research，MIT License）：60,000 训练 / 10,000 测试，28×28 灰度图，10 类。本项目从训练集切分 5,000 张作验证集（seed=42），实际训练 55,000 张。来源：https://github.com/zalandoresearch/fashion-mnist ，由 torchvision 自动下载。

## 环境与复现
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib scikit-learn pandas seaborn
python main.py
```
固定 seed=42，epochs=8，batch=128，Adam lr=0.001，CPU 训练。实际版本见 `results/results.json` 生成时的日志 `results/train.log`。

## 结果（真实运行，2026-12-09，见 results/summary.md）
| 模型 | Test Acc | Macro F1 | 训练时间 |
|---|---|---|---|
| MLP | 0.8850 | 0.8849 | 210.2s |
| SimpleCNN | **0.9150** | **0.9144** | 783.1s |
| ImprovedCNN | 0.8698 | 0.8655 | 1164.2s |

注意：ImprovedCNN（BN+Dropout+数据增强联合改进）在仅 8 epoch 下**低于** SimpleCNN，其验证曲线到第 8 epoch 仍在上升、尚未收敛——这是增强+Dropout 延缓收敛的真实结果，分析见 report_outline.md 第 6 部分，不要误读为改进手段无效。

完整指标、每类准确率、混淆矩阵见 `results/results.json` 与 `results/summary.md`；图表见 `results/figures/`。

## 目录结构
```
main.py  src/model.py  src/dataset.py  src/train.py  src/evaluate.py
results/results.json  results/summary.md  results/figures/*.png
report_outline.md
```
