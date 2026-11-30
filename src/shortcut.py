"""Is the model looking at the lungs or at the edges? Three tests over the whole test set.

Run from the repo root (after evaluate.py):
    python -m src.shortcut --run-name resnet18_seed42

The Grad-CAM figure showed heat on ECG electrodes for a few hand-picked images. Eight images
prove nothing either way, so here we measure it on all 624 test images:

1. Occlusion map: grey out each cell of a 7x7 grid, one at a time, and record how much the
   pneumonia logit drops. Averaged over images, this shows which regions the model's decision
   depends on. We use logits, not probabilities: most probabilities are saturated near 0 or 1,
   where even a big change in evidence barely moves the probability.
2. Masking test: grey out the outer border (49% of the image area, where electrodes, wires
   and text markers usually sit) versus a central square of the same area (mostly lungs and
   heart). If the model reads the lungs, masking the centre should hurt far more.
3. Grad-CAM share: for every image, the fraction of Grad-CAM heat that falls in that same
   border, compared with the 49% you would expect if heat were spread evenly.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.data import get_loader
from src.evaluate import metrics_at_threshold
from src.gradcam import GradCAM
from src.model import get_device, gradcam_layer, load_checkpoint

GRID = 7  # 224 / 7 = 32-pixel cells
BORDER = 32  # pixels masked on each side: 224^2 - 160^2 = 49% of the image


def border_mask(size, width=BORDER):
    """Boolean (size x size) array, True on the outer border."""
    mask = np.ones((size, size), dtype=bool)
    mask[width:size - width, width:size - width] = False
    return mask


def center_mask(size, area):
    """Boolean (size x size) array, True on a central square covering about `area` pixels."""
    side = int(round(np.sqrt(area)))
    start = (size - side) // 2
    mask = np.zeros((size, size), dtype=bool)
    mask[start:start + side, start:start + side] = True
    return mask


@torch.no_grad()
def run_occlusion(model, loader, device):
    """Returns dict of numpy arrays: base logits, logits under border/centre masking,
    the per-cell logit drops (N x GRID x GRID) and labels."""
    size = loader.dataset[0][0].shape[-1]
    cell = size // GRID
    masks = {"border": border_mask(size)}
    masks["center"] = center_mask(size, masks["border"].sum())
    masks = {k: torch.from_numpy(v).to(device) for k, v in masks.items()}

    out = {"base": [], "border": [], "center": [], "drops": [], "labels": []}
    for images, labels in loader:
        images = images.to(device)
        base = model(images).squeeze(1)
        out["base"].append(base.cpu())
        out["labels"].append(labels.ravel())
        for name, mask in masks.items():
            # 0 after normalisation = the ImageNet mean colour, a neutral grey
            out[name].append(model(images.masked_fill(mask, 0.0)).squeeze(1).cpu())
        drops = torch.zeros(len(images), GRID, GRID)
        for r in range(GRID):
            for c in range(GRID):
                occluded = images.clone()
                occluded[:, :, r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = 0.0
                drops[:, r, c] = (base - model(occluded).squeeze(1)).cpu()
        out["drops"].append(drops)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def gradcam_border_share(model, loader, device, arch):
    """Fraction of each image's Grad-CAM heat that lies in the border region."""
    cam = GradCAM(model, gradcam_layer(model, arch))
    shares = []
    for images, _ in loader:
        for image in images:
            heatmap, _ = cam(image.unsqueeze(0).to(device))
            mask = border_mask(heatmap.shape[0])
            shares.append(heatmap[mask].sum() / (heatmap.sum() + 1e-8))
    return np.array(shares)


def summarise(logits, labels, threshold, base_preds):
    probs = 1 / (1 + np.exp(-logits))
    m = metrics_at_threshold(labels, probs, threshold)
    return {"auc": roc_auc_score(labels, probs), "sensitivity": m["sensitivity"],
            "specificity": m["specificity"],
            "decisions_changed": float(((probs >= threshold) != base_preds).mean())}


def positive_share(drop_map, region):
    """Share of the positive logit drop that falls inside `region`.
    None if no cell has a positive drop (nothing to take a share of)."""
    positive = np.clip(drop_map, 0, None)
    total = positive.sum()
    return float(positive[region].sum() / total) if total > 0 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="resnet18_seed42")
    args = parser.parse_args()
    out_dir = f"results/runs/{args.run_name}"

    device = get_device()
    model, checkpoint = load_checkpoint(f"checkpoints/{args.run_name}.pt", device)
    size = checkpoint["image_size"]
    with open(f"{out_dir}/metrics.json") as f:
        threshold = json.load(f)["test_at_chosen_threshold"]["threshold"]
    loader = get_loader("test", size, batch_size=32)

    r = run_occlusion(model, loader, device)
    labels = r["labels"].astype(int)
    base_preds = 1 / (1 + np.exp(-r["base"])) >= threshold
    masking = {name: summarise(r[name], labels, threshold, base_preds)
               for name in ["base", "border", "center"]}

    shares = gradcam_border_share(model, loader, device, checkpoint.get("arch", "resnet18"))
    border_area = border_mask(size).mean()

    tp = (labels == 1) & base_preds
    tn = (labels == 0) & ~base_preds
    drop_maps = {"true positives": r["drops"][tp].mean(0), "true negatives": r["drops"][tn].mean(0)}
    ring = np.ones((GRID, GRID), dtype=bool)
    ring[1:-1, 1:-1] = False  # the outer ring of 24 cells = the same 32px border

    results = {
        "masking": masking,
        "border_area_fraction": float(border_area),
        "gradcam_border_share_mean": {
            "pneumonia images": float(shares[labels == 1].mean()),
            "normal images": float(shares[labels == 0].mean()),
        },
        "gradcam_border_share_above_half": float((shares > 0.5).mean()),
        "occlusion_border_share_of_positive_drop": {
            name: positive_share(m, ring) for name, m in drop_maps.items()},
    }
    with open(f"{out_dir}/shortcut.json", "w") as f:
        json.dump(results, f, indent=2)

    # Figure: occlusion maps over the mean test X-ray, then the masking bar chart.
    mean_xray = loader.dataset.imgs.mean(0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (name, m) in zip(axes[:2], drop_maps.items()):
        ax.imshow(mean_xray, cmap="gray")
        lim = np.abs(m).max()
        im = ax.imshow(np.kron(m, np.ones((size // GRID, size // GRID))), cmap="RdBu_r",
                       vmin=-lim, vmax=lim, alpha=0.45)
        ax.set_title(f"Occlusion: mean logit drop, {name}\n(red = region supports 'pneumonia')", fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    names = {"base": "no masking", "border": "border masked\n(49% of image)",
             "center": "centre masked\n(same area)"}
    x = np.arange(3)
    for i, metric in enumerate(["auc", "sensitivity", "specificity"]):
        axes[2].bar(x + (i - 1) * 0.27, [masking[k][metric] for k in names], width=0.27, label=metric)
    axes[2].set_xticks(x, names.values(), fontsize=9)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title(f"Test performance when regions are hidden\n(threshold {threshold:.3f})", fontsize=10)
    axes[2].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/shortcut.png", dpi=150)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
