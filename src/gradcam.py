"""Grad-CAM: which parts of the X-ray pushed the model towards "pneumonia"?

Run from the repo root (after evaluate.py):
    python -m src.gradcam --run-name resnet18_seed42

Idea (Selvaraju et al., 2017): take the last convolutional block (layer4, a 7x7 grid of
512 feature maps for a 224px input). The gradient of the pneumonia logit with respect
to each feature map says how much that map matters. Weight each map by its average
gradient, sum them, keep only the positive part (ReLU), and upsample to image size.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data import CLASS_NAMES, get_dataset, get_transforms
from src.model import get_device, gradcam_layer, load_checkpoint


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        # Forward hook: runs every time target_layer produces an output.
        target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:
            # Tensor hook: runs during backward() and hands us the gradient for this output.
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad

    def __call__(self, image_tensor):
        """image_tensor: shape (1, 3, H, W). Returns (heatmap HxW in [0, 1], P(pneumonia))."""
        self.model.eval()
        self.model.zero_grad()
        logit = self.model(image_tensor)  # shape (1, 1)
        logit[0, 0].backward()  # gradients of the pneumonia score

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, 512, 1, 1): importance of each map
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))  # (1, 1, 7, 7)
        cam = F.interpolate(cam, size=image_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)  # scale to [0, 1] for display
        return cam, torch.sigmoid(logit).item()


def pick_examples(predictions, threshold, per_group=2):
    """The most confident examples from each confusion-matrix cell, so the figure shows
    both what the model gets right and how it fails."""
    df = predictions.copy()
    df["pred"] = (df["prob_pneumonia"] >= threshold).astype(int)
    groups = {
        "True positive": df[(df.label == 1) & (df.pred == 1)].nlargest(per_group, "prob_pneumonia"),
        "True negative": df[(df.label == 0) & (df.pred == 0)].nsmallest(per_group, "prob_pneumonia"),
        "False negative": df[(df.label == 1) & (df.pred == 0)].nsmallest(per_group, "prob_pneumonia"),
        "False positive": df[(df.label == 0) & (df.pred == 1)].nlargest(per_group, "prob_pneumonia"),
    }
    return [(name, int(i)) for name, rows in groups.items() for i in rows["index"]]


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
    predictions = pd.read_csv(f"{out_dir}/test_predictions.csv")

    raw_test = get_dataset("test", size=size, transform=None)  # PIL images, for display
    to_tensor = get_transforms(train=False)
    cam = GradCAM(model, gradcam_layer(model, checkpoint.get("arch", "resnet18")))

    examples = pick_examples(predictions, threshold)
    fig, axes = plt.subplots(2, len(examples), figsize=(2.6 * len(examples), 5.8))
    for col, (group, idx) in enumerate(examples):
        image, label = raw_test[idx]
        heatmap, prob = cam(to_tensor(image).unsqueeze(0).to(device))
        axes[0, col].imshow(image, cmap="gray")
        axes[0, col].set_title(f"{group}\ntrue: {CLASS_NAMES[int(label[0])]}", fontsize=9)
        axes[1, col].imshow(image, cmap="gray")
        axes[1, col].imshow(heatmap, cmap="jet", alpha=0.4)
        axes[1, col].set_title(f"P(pneumonia) = {prob:.2f}", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Grad-CAM on test images (decision threshold {threshold:.3f})")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/gradcam.png", dpi=150)
    print(f"Saved {out_dir}/gradcam.png with {len(examples)} examples")


if __name__ == "__main__":
    main()
