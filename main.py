"""一键运行: MLP vs SimpleCNN vs ImprovedCNN on Fashion-MNIST, seed=42, epochs=8"""
import os, json, random, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.model import MLP, SimpleCNN, ImprovedCNN
from src.dataset import get_dataloaders, CLASS_NAMES
from src.train import train_one
from src.evaluate import evaluate

SEED=42; EPOCHS=8; BATCH=128; LR=0.001; DEVICE="cpu"

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def main():
    set_seed(SEED)
    os.makedirs("results/figures", exist_ok=True); os.makedirs("results/checkpoints", exist_ok=True)
    experiments=[
        ("MLP", MLP, False),
        ("SimpleCNN", SimpleCNN, False),
        ("ImprovedCNN", ImprovedCNN, True),  # BN+Dropout in model, augmentation here
    ]
    results={}; histories={}
    all_test={}  # store for plots
    for name, cls, aug in experiments:
        print(f"\n=== {name} (augmented={aug}) ===", flush=True)
        train_loader, val_loader, test_loader, test_ds = get_dataloaders(batch_size=BATCH, seed=SEED, augmented=aug)
        model, hist, elapsed, best_val = train_one(cls(), train_loader, val_loader, epochs=EPOCHS, lr=LR, device=DEVICE)
        metrics, ys, ps = evaluate(model, test_loader, DEVICE)
        metrics["training_time_sec"]=round(elapsed,2); metrics["best_val_accuracy"]=float(best_val)
        metrics["epochs_run"]=len(hist["train_loss"]); metrics["history"]=hist
        results[name]=metrics; histories[name]=hist; all_test[name]=(ys,ps,model,test_loader)
        torch.save(model.state_dict(), f"results/checkpoints/{name}_best.pt")
        print(f"{name}: test_acc={metrics['accuracy']:.4f} macroF1={metrics['f1_macro']:.4f} time={elapsed:.1f}s", flush=True)

    with open("results/results.json","w") as f: json.dump(results,f,indent=2,ensure_ascii=False)

    # --- figures ---
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    for name,h in histories.items():
        axes[0].plot(h["train_loss"],label=f"{name} train"); axes[0].plot(h["val_loss"],"--",label=f"{name} val")
        axes[1].plot(h["train_acc"],label=f"{name} train"); axes[1].plot(h["val_acc"],"--",label=f"{name} val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(fontsize=7); axes[0].grid(True,alpha=.3)
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend(fontsize=7); axes[1].grid(True,alpha=.3)
    plt.tight_layout(); plt.savefig("results/figures/training_curves.png",dpi=150); plt.close()

    # confusion matrix improved
    cm=np.array(results["ImprovedCNN"]["confusion_matrix"])
    plt.figure(figsize=(8,6)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix - ImprovedCNN"); plt.tight_layout()
    plt.savefig("results/figures/confusion_matrix_improved.png",dpi=150); plt.close()

    # per class accuracy
    x=np.arange(len(CLASS_NAMES)); w=0.25
    plt.figure(figsize=(11,5))
    for i,name in enumerate(results):
        plt.bar(x+(i-1)*w, results[name]["per_class_accuracy"], width=w, label=name)
    plt.xticks(x, CLASS_NAMES, rotation=30, ha="right"); plt.ylim(0,1.05); plt.ylabel("Accuracy"); plt.legend(); plt.grid(True,axis="y",alpha=.3)
    plt.title("Per-class Accuracy"); plt.tight_layout(); plt.savefig("results/figures/per_class_accuracy.png",dpi=150); plt.close()

    # sample predictions from ImprovedCNN
    ys,ps,model,test_loader = all_test["ImprovedCNN"]
    # collect raw images
    from torchvision import datasets, transforms
    raw=datasets.FashionMNIST("./data",train=False,download=True)
    correct_idx=[i for i in range(len(ys)) if ys[i]==ps[i]][:4]
    wrong_idx=[i for i in range(len(ys)) if ys[i]!=ps[i]][:4]
    idxs=correct_idx+wrong_idx
    fig,axes=plt.subplots(2,4,figsize=(10,5))
    for ax,i in zip(axes.flat, idxs):
        img,_=raw[i]; ax.imshow(img,cmap="gray"); ax.axis("off")
        ok="OK" if ys[i]==ps[i] else "WRONG"
        ax.set_title(f"{ok}\ntrue:{CLASS_NAMES[ys[i]]}\npred:{CLASS_NAMES[ps[i]]}",fontsize=8)
    plt.tight_layout(); plt.savefig("results/figures/sample_predictions.png",dpi=150); plt.close()

    # summary.md
    lines=["# 实验结果汇总 (真实运行, seed=42, epochs=8, batch=128, Adam lr=0.001, CPU)\n",
           "| 模型 | Test Acc | Macro P | Macro R | Macro F1 | Best Val Acc | 训练时间(s) | 实际Epochs |",
           "|---|---|---|---|---|---|---|---|"]
    for n,m in results.items():
        lines.append(f"| {n} | {m['accuracy']:.4f} | {m['precision_macro']:.4f} | {m['recall_macro']:.4f} | {m['f1_macro']:.4f} | {m['best_val_accuracy']:.4f} | {m['training_time_sec']} | {m['epochs_run']} |")
    lines.append("\n## 每类准确率\n")
    lines.append("| 类别 | "+" | ".join(results.keys())+" |"); lines.append("|---|"+"---|"*len(results))
    for ci,cn in enumerate(CLASS_NAMES):
        lines.append(f"| {cn} | "+" | ".join(f"{results[n]['per_class_accuracy'][ci]:.4f}" for n in results)+" |")
    lines.append("\n图表: figures/training_curves.png, confusion_matrix_improved.png, per_class_accuracy.png, sample_predictions.png\n")
    with open("results/summary.md","w") as f: f.write("\n".join(lines))
    print("\nDone. Results saved to results/results.json")

if __name__=="__main__":
    main()
