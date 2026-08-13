"""
train.py — Training loop with class-weighted loss to handle imbalance
(disease datasets are rarely balanced: healthy fish are usually
over-represented relative to any single rare disease).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import build_datasets
from model import build_model


def compute_class_weights(dataset, num_classes: int, device):
    """Inverse-frequency class weights: rarer classes get a higher weight so
    the loss doesn't just learn to always predict the majority class."""
    counts = Counter()
    # Works for both ImageFolder/Subset (has .targets or nested) and our
    # SyntheticFishDataset (has .samples of (label_name, i)).
    if hasattr(dataset, "samples") and hasattr(dataset, "class_to_idx"):
        for label, _ in dataset.samples:
            counts[dataset.class_to_idx[label]] += 1
    elif hasattr(dataset, "dataset"):  # torch.utils.data.Subset
        base = dataset.dataset
        for i in dataset.indices:
            counts[base.targets[i]] += 1
    else:
        for i in range(len(dataset)):
            _, y = dataset[i]
            counts[int(y)] += 1

    total = sum(counts.values())
    weights = torch.zeros(num_classes)
    for c in range(num_classes):
        n_c = max(counts.get(c, 1), 1)
        weights[c] = total / (num_classes * n_c)
    return weights.to(device)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds, val_ds, class_names = build_datasets(
        data_dir=args.data_dir, demo=args.demo, demo_n=args.demo_n
    )
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(args.model, num_classes).to(device)

    class_weights = compute_class_weights(train_ds, num_classes, device)
    print(f"Class weights (inverse frequency): {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)

    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        val_loss, val_acc = evaluate_loop(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:2d}/{args.epochs} | train_loss={train_loss:.4f} "
              f"| val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "class_names": class_names,
                "model_name": args.model,
            }, Path(args.out_dir) / "best_model.pt")

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out_dir) / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"Best val acc: {best_val_acc:.4f}. Model saved to {args.out_dir}/best_model.pt")
    return model, val_loader, class_names, device


@torch.no_grad()
def evaluate_loop(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def parse_args():
    p = argparse.ArgumentParser(description="Train a fish disease classifier")
    p.add_argument("--data-dir", type=str, default=None,
                    help="Path to ImageFolder-style dataset (healthy/, disease_x/, ...)")
    p.add_argument("--demo", action="store_true",
                    help="Use synthetic demo data instead of --data-dir")
    p.add_argument("--demo-n", type=int, default=150,
                    help="Images per class to generate in demo mode")
    p.add_argument("--model", choices=["simple_cnn", "transfer"], default="transfer")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out-dir", type=str, default="outputs")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
