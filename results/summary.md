# 实验结果汇总 (真实运行, seed=42, epochs=8, batch=128, Adam lr=0.001, CPU)

| 模型 | Test Acc | Macro P | Macro R | Macro F1 | Best Val Acc | 训练时间(s) | 实际Epochs |
|---|---|---|---|---|---|---|---|
| MLP | 0.8850 | 0.8865 | 0.8850 | 0.8849 | 0.8860 | 210.19 | 8 |
| SimpleCNN | 0.9150 | 0.9155 | 0.9150 | 0.9144 | 0.9156 | 783.14 | 8 |
| ImprovedCNN | 0.8698 | 0.8686 | 0.8698 | 0.8655 | 0.8720 | 1164.17 | 8 |

## 每类准确率

| 类别 | MLP | SimpleCNN | ImprovedCNN |
|---|---|---|---|
| T-shirt/top | 0.8520 | 0.9230 | 0.8560 |
| Trouser | 0.9780 | 0.9840 | 0.9660 |
| Pullover | 0.7470 | 0.8860 | 0.8650 |
| Dress | 0.8570 | 0.9130 | 0.8970 |
| Coat | 0.8650 | 0.8600 | 0.8250 |
| Sandal | 0.9740 | 0.9900 | 0.9550 |
| Shirt | 0.7060 | 0.6960 | 0.4630 |
| Sneaker | 0.9570 | 0.9560 | 0.9630 |
| Bag | 0.9710 | 0.9740 | 0.9710 |
| Ankle boot | 0.9430 | 0.9680 | 0.9370 |

图表: figures/training_curves.png, confusion_matrix_improved.png, per_class_accuracy.png, sample_predictions.png
