"""Evaluate the trained model on the held-out test set.

Run from the repo root (after training):
    python -m src.evaluate --run-name resnet18_seed42 --target-sensitivity 0.95

1. Predicts P(pneumonia) for every validation and test image.
2. Picks a decision threshold on the VALIDATION set that reaches the target sensitivity
   (missing pneumonia is worse than a false alarm). The test set is never used to choose
   anything, so the test numbers stay an honest estimate.
3. Reports test metrics at the default 0.5 threshold and at the chosen one, with
   bootstrap 95% confidence intervals, and saves plots to results/runs/<run-name>/.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve

from src.data import CLASS_NAMES, get_loader
from src.model import get_device, load_checkpoint


@torch.no_grad()  # no gradients needed for prediction: faster and uses less memory
def predict(model, loader, device):
    """Returns (probabilities of pneumonia, true labels) as 1-D numpy arrays."""
    model.eval()
    probs, labels = [], []
    for images, y in loader:
        logits = model(images.to(device))
        probs.append(torch.sigmoid(logits).cpu())
        labels.append(y)
    return torch.cat(probs).numpy().ravel(), torch.cat(labels).numpy().ravel().astype(int)


def metrics_at_threshold(labels, probs, threshold):
    """Confusion-matrix counts and the metrics a clinician would ask about."""
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    sensitivity = tp / (tp + fn)  # of the real pneumonia cases, the share we caught
    specificity = tn / (tn + fp)  # of the real normal cases, the share we correctly cleared
    ppv = tp / (tp + fp) if tp + fp else float("nan")  # precision: P(pneumonia | flagged)
    npv = tn / (tn + fn) if tn + fn else float("nan")  # P(normal | cleared)
    return {
        "threshold": float(threshold),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "f1": 2 * ppv * sensitivity / (ppv + sensitivity) if tp else 0.0,
        "accuracy": (tp + tn) / len(labels),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def pick_threshold(labels, probs, target_sensitivity):
    """The highest threshold that still reaches the target sensitivity.
    A higher threshold means fewer false alarms, so this keeps specificity as high
    as possible while meeting the sensitivity requirement."""
    # drop_intermediate=False keeps every distinct score as a candidate threshold; by default
    # sklearn drops points that don't change the ROC curve's shape, which can skip the exact
    # highest threshold we want.
    _, tpr, thresholds = roc_curve(labels, probs, drop_intermediate=False)
    # roc_curve lists thresholds from high to low, so tpr only goes up.
    # np.argmax on a boolean array returns the first True: the first threshold to hit the target.
    return float(thresholds[np.argmax(tpr >= target_sensitivity)])


def bootstrap_ci(labels, probs, threshold, n_boot=1000, seed=0):
    """95% confidence intervals by resampling the test set with replacement.
    The test set is small (624 images), so a single number overstates our certainty."""
    rng = np.random.default_rng(seed)
    stats = {"auc": [], "sensitivity": [], "specificity": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        sample_labels, sample_probs = labels[idx], probs[idx]
        if sample_labels.min() == sample_labels.max():  # need both classes in the sample
            continue
        m = metrics_at_threshold(sample_labels, sample_probs, threshold)
        stats["auc"].append(roc_auc_score(sample_labels, sample_probs))
        stats["sensitivity"].append(m["sensitivity"])
        stats["specificity"].append(m["specificity"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def plot_confusion_matrices(labels, probs, thresholds, path):
    fig, axes = plt.subplots(1, len(thresholds), figsize=(5 * len(thresholds), 4.2))
    for ax, (name, thr) in zip(axes, thresholds.items()):
        ConfusionMatrixDisplay.from_predictions(
            labels, (probs >= thr).astype(int), display_labels=CLASS_NAMES,
            cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(f"{name} (threshold {thr:.3f})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(labels, probs, thresholds, path):
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"ResNet18 (AUC = {roc_auc_score(labels, probs):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="chance")
    for (name, thr), marker in zip(thresholds.items(), ["o", "s"]):
        m = metrics_at_threshold(labels, probs, thr)
        ax.plot(1 - m["specificity"], m["sensitivity"], marker, markersize=9,
                label=f"{name}: sens {m['sensitivity']:.2f}, spec {m['specificity']:.2f}")
    ax.set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
           title="ROC curve, test set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_probability_histogram(labels, probs, thresholds, path):
    """Where each class's predicted probabilities fall, with the thresholds drawn on."""
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 41)
    ax.hist(probs[labels == 0], bins=bins, alpha=0.6, label="truly normal")
    ax.hist(probs[labels == 1], bins=bins, alpha=0.6, label="truly pneumonia")
    for (name, thr), style in zip(thresholds.items(), ["--", "-"]):
        ax.axvline(thr, color="black", linestyle=style, label=f"{name} = {thr:.3f}")
    ax.set(xlabel="Predicted probability of pneumonia", ylabel="Number of test images",
           title="Predicted probabilities by true class, test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="resnet18_seed42")
    parser.add_argument("--target-sensitivity", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = get_device()
    out_dir = f"results/runs/{args.run_name}"
    model, checkpoint = load_checkpoint(f"checkpoints/{args.run_name}.pt", device)
    size = checkpoint["image_size"]
    print(f"Loaded model from epoch {checkpoint['epoch']} (val AUC {checkpoint['val_auc']:.4f})")

    val_probs, val_labels = predict(model, get_loader("val", size, args.batch_size), device)
    test_probs, test_labels = predict(model, get_loader("test", size, args.batch_size), device)

    threshold = pick_threshold(val_labels, val_probs, args.target_sensitivity)
    thresholds = {"default": 0.5, "chosen": threshold}

    results = {
        "run_name": args.run_name,
        "arch": checkpoint.get("arch", "resnet18"),
        "seed": checkpoint.get("seed", 42),
        "pretrained": not checkpoint.get("no_pretrained", False),
        "class_weight": not checkpoint.get("no_class_weight", False),
        "image_size": size,
        "best_epoch": checkpoint["epoch"],
        "target_sensitivity": args.target_sensitivity,
        "val_auc": roc_auc_score(val_labels, val_probs),
        "test_auc": roc_auc_score(test_labels, test_probs),
        "val_at_chosen_threshold": metrics_at_threshold(val_labels, val_probs, threshold),
        "test_at_default_threshold": metrics_at_threshold(test_labels, test_probs, 0.5),
        "test_at_chosen_threshold": metrics_at_threshold(test_labels, test_probs, threshold),
        "test_ci95_at_chosen_threshold": bootstrap_ci(test_labels, test_probs, threshold),
    }
    with open(f"{out_dir}/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame({"label": test_labels, "prob_pneumonia": test_probs}).to_csv(
        f"{out_dir}/test_predictions.csv", index_label="index")

    plot_confusion_matrices(test_labels, test_probs, thresholds, f"{out_dir}/confusion_matrix.png")
    plot_roc(test_labels, test_probs, thresholds, f"{out_dir}/roc_curve.png")
    plot_probability_histogram(test_labels, test_probs, thresholds, f"{out_dir}/probability_histogram.png")

    print(f"\nValidation AUC {results['val_auc']:.4f} | Test AUC {results['test_auc']:.4f}")
    print(f"Threshold chosen on validation for sensitivity >= {args.target_sensitivity}: {threshold:.4f}\n")
    table = pd.DataFrame({"default 0.5": results["test_at_default_threshold"],
                          f"chosen {threshold:.3f}": results["test_at_chosen_threshold"]})
    print(table.drop("threshold").round(4).to_string())
    ci = results["test_ci95_at_chosen_threshold"]
    print("\n95% bootstrap CIs at the chosen threshold:")
    for k, (lo, hi) in ci.items():
        print(f"  {k:12s} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
