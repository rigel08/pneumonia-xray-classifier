"""Fine-tune ResNet18 on PneumoniaMNIST.

Run from the repo root:
    python -m src.train                                   # main model: ResNet18, seed 42
    python -m src.train --seed 7 --run-name resnet18_seed7
    python -m src.train --no-pretrained --run-name resnet18_scratch   # ablation

Saves the best model (by validation ROC-AUC) to checkpoints/<run-name>.pt and the
per-epoch history to results/runs/<run-name>/ (history.json, training_curves.png).
"""
import argparse
import json
import os
import random
import time

import matplotlib

matplotlib.use("Agg")  # save plots to files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from src.data import class_counts, get_loader
from src.model import ARCHITECTURES, build_model, get_device


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, otherwise just evaluates.
    Returns (mean loss, ROC-AUC)."""
    training = optimizer is not None
    model.train(training)  # turns dropout/batch-norm updates on for training, off for eval
    total_loss, all_probs, all_labels = 0.0, [], []

    with torch.set_grad_enabled(training):  # no gradient bookkeeping during evaluation
        for images, labels in loader:
            images = images.to(device)
            labels = labels.float().to(device)  # shape (batch, 1), values 0 or 1
            logits = model(images)  # shape (batch, 1)
            loss = loss_fn(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(images)
            all_probs.append(torch.sigmoid(logits).detach().cpu())
            all_labels.append(labels.cpu())

    probs = torch.cat(all_probs).numpy().ravel()
    labels = torch.cat(all_labels).numpy().ravel()
    return total_loss / len(loader.dataset), roc_auc_score(labels, probs)


def plot_history(history, path):
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], marker="o", label="validation")
    ax1.set(title="Weighted BCE loss", xlabel="epoch", ylabel="loss")
    ax1.legend()
    ax2.plot(epochs, [h["train_auc"] for h in history], marker="o", label="train")
    ax2.plot(epochs, [h["val_auc"] for h in history], marker="o", label="validation")
    ax2.set(title="ROC-AUC", xlabel="epoch", ylabel="AUC")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--size", type=int, default=224, choices=[28, 64, 128, 224])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arch", default="resnet18", choices=ARCHITECTURES)
    parser.add_argument("--no-pretrained", action="store_true", help="train from random weights")
    parser.add_argument("--no-class-weight", action="store_true", help="plain BCE, no pos_weight")
    parser.add_argument("--run-name", default="resnet18_seed42")
    args = parser.parse_args()
    out_dir = f"results/runs/{args.run_name}"

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    train_loader = get_loader("train", size=args.size, batch_size=args.batch_size)
    val_loader = get_loader("val", size=args.size, batch_size=args.batch_size)

    # Class imbalance: the training set has about 3x more pneumonia than normal images.
    # pos_weight = n_normal / n_pneumonia scales the pneumonia term of the loss so both
    # classes contribute equally overall, and the model can't win by favouring the
    # majority class. Our clinical preference (catch pneumonia) is applied later,
    # explicitly, through the decision threshold in evaluate.py.
    n_normal, n_pneumonia = class_counts(train_loader.dataset)
    pos_weight = torch.tensor([1.0 if args.no_class_weight else n_normal / n_pneumonia], device=device)
    print(f"Train: {n_normal} normal, {n_pneumonia} pneumonia -> pos_weight {pos_weight.item():.3f}")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    # Fine-tune all layers with a small learning rate so the pretrained features are
    # adjusted gently rather than overwritten.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    history, best_auc = [], 0.0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_auc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_auc = run_epoch(model, val_loader, loss_fn, device)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_auc=train_auc,
                            val_loss=val_loss, val_auc=val_auc))

        # Keep the epoch with the best validation AUC (a simple form of early stopping).
        saved = ""
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_auc": val_auc,
                        "image_size": args.size,
                        **vars(args)},  # arch, seed, lr, ... so evaluation can rebuild and report it
                       f"checkpoints/{args.run_name}.pt")
            saved = "  <- saved"
        print(f"Epoch {epoch:2d}/{args.epochs} | train loss {train_loss:.4f} AUC {train_auc:.4f} | "
              f"val loss {val_loss:.4f} AUC {val_auc:.4f} | {time.time() - start:.0f}s{saved}")

    with open(f"{out_dir}/history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_history(history, f"{out_dir}/training_curves.png")
    print(f"Best validation AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
