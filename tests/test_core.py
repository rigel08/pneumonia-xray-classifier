"""Fast unit tests: no dataset download, CPU only.

    pytest -q
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data import get_transforms
from src.evaluate import bootstrap_ci, metrics_at_threshold, pick_threshold
from src.gradcam import GradCAM
from src.model import build_model, gradcam_layer
from src.shortcut import border_mask, center_mask


# ---------- metrics ----------
def test_metrics_at_threshold_hand_counted():
    labels = np.array([1, 1, 1, 0, 0])
    probs = np.array([0.9, 0.6, 0.2, 0.7, 0.1])
    m = metrics_at_threshold(labels, probs, 0.5)
    # predictions: 1 1 0 1 0 -> TP=2, FN=1, FP=1, TN=1
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 1)
    assert m["sensitivity"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(1 / 2)
    assert m["ppv"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(3 / 5)


def test_threshold_is_inclusive():
    # a probability exactly at the threshold counts as positive
    m = metrics_at_threshold(np.array([1, 0]), np.array([0.5, 0.4]), 0.5)
    assert m["tp"] == 1 and m["tn"] == 1


def test_pick_threshold_meets_target_and_is_the_highest_that_does():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 500)
    probs = np.clip(labels * 0.3 + rng.random(500) * 0.7, 0, 1)
    target = 0.95
    thr = pick_threshold(labels, probs, target)
    assert metrics_at_threshold(labels, probs, thr)["sensitivity"] >= target
    # any higher threshold among the observed scores must miss the target
    higher = np.unique(probs[probs > thr])
    if len(higher):
        assert metrics_at_threshold(labels, probs, higher[0])["sensitivity"] < target


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 300)
    probs = np.clip(labels * 0.4 + rng.random(300) * 0.6, 0, 1)
    ci = bootstrap_ci(labels, probs, 0.5, n_boot=200)
    point = metrics_at_threshold(labels, probs, 0.5)
    for key in ["sensitivity", "specificity"]:
        lo, hi = ci[key]
        assert lo <= point[key] <= hi


# ---------- data ----------
def test_transforms_give_normalised_three_channel_tensor():
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8))
    for train in [True, False]:
        x = get_transforms(train)(image)
        assert x.shape == (3, 64, 64)
        assert torch.allclose(x[0] * 0.229 + 0.485, x[1] * 0.224 + 0.456, atol=1e-5)  # same grey in each channel


def test_eval_transform_is_deterministic():
    image = Image.fromarray(np.full((32, 32), 128, dtype=np.uint8))
    t = get_transforms(train=False)
    assert torch.equal(t(image), t(image))


# ---------- model and Grad-CAM ----------
@pytest.mark.parametrize("arch", ["resnet18", "efficientnet_b0"])
def test_model_outputs_one_logit_per_image(arch):
    model = build_model(arch, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 64, 64)).shape == (2, 1)


def test_unknown_architecture_raises():
    with pytest.raises(ValueError):
        build_model("vgg16", pretrained=False)


def test_gradcam_heatmap_matches_input_and_is_scaled():
    torch.manual_seed(0)
    model = build_model("resnet18", pretrained=False)
    cam = GradCAM(model, gradcam_layer(model, "resnet18"))
    heatmap, prob = cam(torch.randn(1, 3, 64, 64))
    assert heatmap.shape == (64, 64)
    assert heatmap.min() >= 0 and heatmap.max() <= 1
    assert 0 <= prob <= 1


# ---------- shortcut masks ----------
def test_border_and_center_masks_cover_equal_area():
    border = border_mask(224, 32)
    assert border.mean() == pytest.approx(1 - (160 / 224) ** 2)
    center = center_mask(224, border.sum())
    assert abs(int(center.sum()) - int(border.sum())) < 2 * 224  # within one row of pixels
    assert not (border & center).any()  # the two regions do not overlap


# ---------- the committed demo model ----------
ROOT = Path(__file__).resolve().parents[1]
# file name prefix -> should the model flag it? (two of these are the model's known mistakes)
EXPECTED_FLAGS = {"pneumonia_caught": True, "normal_cleared": False,
                  "pneumonia_MISSED": False, "normal_FALSE_ALARM": True}


def test_committed_weights_reproduce_the_example_decisions():
    export = torch.load(ROOT / "weights/model.pt", map_location="cpu")
    model = build_model(export["arch"], pretrained=False)
    model.load_state_dict(export["model_state"])
    model.eval()
    transform = get_transforms(train=False)
    files = sorted((ROOT / "examples").glob("*.png"))
    assert len(files) == len(EXPECTED_FLAGS)
    for path in files:
        expected = next(v for k, v in EXPECTED_FLAGS.items() if path.name.startswith(k))
        with torch.no_grad():
            prob = torch.sigmoid(model(transform(Image.open(path)).unsqueeze(0))).item()
        assert (prob >= export["threshold"]) == expected, f"{path.name}: {prob:.3f}"
