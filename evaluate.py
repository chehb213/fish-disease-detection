"""
evaluate.py — Confusion matrix + per-class precision/recall/F1.

Accuracy alone is misleading for imbalanced medical-style classification
(a model that always predicts "healthy" can still score high accuracy while
missing every real disease case). We report per-class recall explicitly
because, clinically, a missed disease (false negative) is usually costlier
than a false alarm on a healthy fish.
"""

import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader

from data import build_datasets
from model import build_model


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved confusion matrix to {out_path}")


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    class_names = checkpoint["class_names"]
    model = build_model(checkpoint["model_name"], len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    _, val_ds, _ = build_datasets(data_dir=args.data_dir, demo=args.demo, demo_n=args.demo_n)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    y_true, y_pred = get_predictions(model, val_loader, device)

    print("\nPer-class precision / recall / F1:\n")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, args.out)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained fish disease classifier")
    p.add_argument("--checkpoint", type=str, default="outputs/best_model.pt")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--demo-n", type=int, default=150)
    p.add_argument("--out", type=str, default="outputs/confusion_matrix.png")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
