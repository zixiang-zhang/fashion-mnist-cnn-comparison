# 报告大纲素材（按作业 6 部分，数字均为真实运行结果）

> 实验：seed=42，epochs=8，batch=128，Adam lr=0.001，CPU，PyTorch 2.15.0+cpu。完整日志 results/train.log，指标 results/results.json。

## 1. 研究问题
- Fashion-MNIST 10 类服装分类中，卷积结构相对 MLP 的增益有多大？
- 在 CNN 上叠加 BatchNorm+Dropout+数据增强（联合改进），在有限训练轮次（8 epoch）下是否一定更好？
- 哪些类别最易混淆（预期：Shirt 与 T-shirt/Pullover/Coat）？

## 2. 数据与环境
- Fashion-MNIST（Zalando，MIT）：60,000 train / 10,000 test，28×28 灰度，10 类；从 train 切 5,000 作 val（seed=42），训练 55,000。
- 环境：Python 3.12.3，torch 2.15.0+cpu，torchvision 0.29.2+cpu，scikit-learn 1.9.1，CPU 训练（无 GPU）。
- 归一化 mean=0.2860, std=0.3530。

## 3. 方法与技术
- MLP：784→256→128→10（ReLU）。
- SimpleCNN：Conv32→Pool→Conv64→Pool→FC128→10。
- ImprovedCNN：SimpleCNN + BatchNorm2d（每卷积层后）+ Dropout(0.5)（全连接前）+ 数据增强（水平翻转/±10°旋转/RandomCrop padding=4，仅训练集、仅此模型）。
- 损失 CrossEntropy，优化器 Adam，验证集最优权重保存（best checkpoint），早停 patience=4（本次三组均未触发，跑满 8 epoch）。

## 4. 设计与实现
- 代码结构：src/model.py / dataset.py / train.py / evaluate.py，main.py 一键复现并自动生成全部图表。
- 评估：accuracy、macro precision/recall/F1、每类准确率、混淆矩阵。

## 5. 实验与结果（真实）
| 模型 | Test Acc | Macro P | Macro R | Macro F1 | Best Val Acc | 训练时间 |
|---|---|---|---|---|---|---|
| MLP | 0.8850 | 0.8865 | 0.8850 | 0.8849 | 0.8860 | 210.2s |
| SimpleCNN | **0.9150** | **0.9155** | **0.9150** | **0.9144** | **0.9156** | 783.1s |
| ImprovedCNN | 0.8698 | 0.8686 | 0.8698 | 0.8655 | 0.8720 | 1164.2s |

- 卷积增益明确：SimpleCNN 比 MLP 高 +3.00 个百分点（Acc）、+2.95（F1）。
- **反直觉结果（必须如实写）**：ImprovedCNN 比 SimpleCNN 低 −4.52 个百分点（Acc 0.8698 vs 0.9150），且训练最慢（1164s，含增强的 CPU 开销与 BN 计算）。
- 每类：最难类均为 Shirt（MLP 0.706 / SimpleCNN 0.696 / Improved 0.463）；最易类 Trouser、Sandal、Bag 均 >0.95。Improved 在 Pullover（0.865 vs MLP 0.747）上有提升，但在 Shirt 上大幅退化。
- 曲线证据：Improved 的 val_acc 从 0.773 单调爬升至 0.872（第 8 epoch 仍在上升，未收敛）；SimpleCNN 第 3 epoch 已达 0.911 后平台/轻微过拟合（train 0.962 vs val 0.914）。

## 6. 分析与思考（消融讨论，不夸大）
- 本实验是**联合消融**（BN+Dropout+增强三者一起加），不能把差距归因到任何单一手段——这是设计局限，报告须明说。
- 最合理的解释是**收敛速度而非上限**：数据增强人为加大训练难度、Dropout(0.5) 降低有效容量，二者都需要更多 epoch 才能兑现泛化收益；8 epoch 下 Improved 明显欠拟合（val 曲线未平台）。BN 本身通常加速收敛，但被增强+Dropout 的变慢效应盖过。
- 注意口径：Improved 的 train_acc 是在增强后的训练数据上评估的，与另两组不可直接比过拟合差距。
- 改进方向（后续工作，非本次结论）：延长到 20–30 epoch、Dropout 降至 0.3、做逐项消融（只 BN / 只 Dropout / 只增强）、多次 seed 求均值±标准差。
- 局限：单 seed、CPU 限制轮次、未做逐项消融、超参未调优。

图表清单：results/figures/training_curves.png、confusion_matrix_improved.png、per_class_accuracy.png、sample_predictions.png
