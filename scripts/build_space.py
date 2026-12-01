"""Assemble everything a Hugging Face Space needs into hf_space/.

    python scripts/build_space.py

It first refreshes weights/model.pt (a 16-bit export of the main model, half the size) and
examples/ (test images), which are committed so the demo runs from a fresh clone.
hf_space/ then contains exactly the files to upload (see docs/DEPLOY.md): the app, the few source
modules it imports, the weights, the examples, requirements.txt and the Space's README.

Before writing, it checks on all 624 test images that the 16-bit weights make the same
decisions as the original checkpoint.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.data import get_dataset, get_loader
from src.evaluate import metrics_at_threshold, predict
from src.gradcam import pick_examples
from src.model import build_model, get_device

RUN = "resnet18_seed42"
OUT = ROOT / "hf_space"
SOURCES = ["__init__.py", "data.py", "model.py", "gradcam.py"]
EXAMPLE_NAMES = {"True positive": "pneumonia_caught", "True negative": "normal_cleared",
                 "False negative": "pneumonia_MISSED", "False positive": "normal_FALSE_ALARM"}


def main():
    checkpoint = torch.load(ROOT / f"checkpoints/{RUN}.pt", map_location="cpu")
    metrics = json.loads((ROOT / f"results/runs/{RUN}/metrics.json").read_text())
    threshold = metrics["test_at_chosen_threshold"]["threshold"]
    size = checkpoint["image_size"]

    half = {k: v.half() if v.is_floating_point() else v for k, v in checkpoint["model_state"].items()}
    export = {"model_state": half, "arch": checkpoint.get("arch", "resnet18"),
              "image_size": size, "threshold": threshold}

    # Same decisions as the original? Compare on the whole test set.
    device = get_device()
    loader = get_loader("test", size, batch_size=64)
    outputs = []
    for state in [checkpoint["model_state"], half]:
        model = build_model(export["arch"], pretrained=False)
        model.load_state_dict(state)
        outputs.append(predict(model.to(device), loader, device))
    (full_probs, labels), (half_probs, _) = outputs
    changed = int(((full_probs >= threshold) != (half_probs >= threshold)).sum())
    result = metrics_at_threshold(labels, half_probs, threshold)
    print(f"16-bit export: largest score change {np.abs(full_probs - half_probs).max():.6f}, "
          f"decisions changed {changed}/{len(labels)}, sensitivity {result['sensitivity']:.4f}, "
          f"specificity {result['specificity']:.4f}")
    if changed:
        raise SystemExit("The 16-bit export changes some decisions; not building the Space.")

    if OUT.exists():
        shutil.rmtree(OUT)  # only ever contains files this script generates
    (OUT / "src").mkdir(parents=True)
    shutil.copy(ROOT / "app.py", OUT / "app.py")
    for name in SOURCES:
        shutil.copy(ROOT / "src" / name, OUT / "src" / name)
    for name in ["README.md", "requirements.txt"]:
        shutil.copy(ROOT / "deploy" / name, OUT / name)
    (ROOT / "weights").mkdir(exist_ok=True)
    torch.save(export, ROOT / "weights/model.pt")

    # One example from each confusion-matrix cell, including both kinds of mistake.
    predictions = pd.read_csv(ROOT / f"results/runs/{RUN}/test_predictions.csv")
    images = get_dataset("test", size=size, transform=None)
    examples = ROOT / "examples"
    examples.mkdir(exist_ok=True)
    for old in examples.glob("*.png"):
        old.unlink()
    for group, index in pick_examples(predictions, threshold, per_group=1):
        images[index][0].save(examples / f"{EXAMPLE_NAMES[group]}_test{index}.png")
    shutil.copy(ROOT / "weights/model.pt", OUT / "model.pt")
    shutil.copytree(examples, OUT / "examples")

    for path in sorted(p for p in OUT.rglob("*") if p.is_file()):
        print(f"  {path.relative_to(OUT)}  {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
