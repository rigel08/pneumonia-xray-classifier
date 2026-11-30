"""Gradio demo: upload a chest X-ray, get the pneumonia score and a Grad-CAM heatmap.

    python app.py      # then open the local URL it prints

The same file runs locally and on Hugging Face Spaces (see DEPLOY.md). It works on CPU.

RESEARCH DEMO ONLY - not a medical device and not for clinical use.
"""
import json
from pathlib import Path

try:  # only present on Hugging Face Spaces; on ZeroGPU hardware it lends a GPU per call
    import spaces  # must be imported before anything touches CUDA
    use_gpu = spaces.GPU
except ImportError:
    def use_gpu(function):
        return function

import gradio as gr
import matplotlib
import numpy as np
import torch
from PIL import Image

from src.data import get_transforms
from src.gradcam import GradCAM
from src.model import build_model, get_device, gradcam_layer

ROOT = Path(__file__).parent
RUN = "resnet18_seed42"  # the main model; see results/summary.md for the others


def load_demo_model():
    """Returns (checkpoint dict including the decision threshold).
    On a Space: model.pt, a small export made by scripts/build_space.py.
    In the repo: the training checkpoint plus the threshold saved by evaluate.py."""
    exported = ROOT / "model.pt"
    if exported.exists():
        return torch.load(exported, map_location="cpu")
    checkpoint = torch.load(ROOT / f"checkpoints/{RUN}.pt", map_location="cpu")
    metrics = json.loads((ROOT / f"results/runs/{RUN}/metrics.json").read_text())
    checkpoint["threshold"] = metrics["test_at_chosen_threshold"]["threshold"]
    return checkpoint


checkpoint = load_demo_model()
arch, size, threshold = checkpoint.get("arch", "resnet18"), checkpoint["image_size"], checkpoint["threshold"]
model = build_model(arch, pretrained=False)
model.load_state_dict(checkpoint["model_state"])  # also converts 16-bit weights back to 32-bit
device = get_device()
model.to(device).eval()
cam = GradCAM(model, gradcam_layer(model, arch))
to_tensor = get_transforms(train=False)
jet = matplotlib.colormaps["jet"]


@use_gpu
def predict(image: Image.Image):
    if image is None:
        raise gr.Error("Upload an X-ray or click one of the examples first.")
    image = image.convert("L").resize((size, size))
    heatmap, prob = cam(to_tensor(image).unsqueeze(0).to(device))
    # Blend the heatmap (coloured with the jet colormap) over the grey X-ray.
    gray = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    overlay = 0.6 * gray + 0.4 * jet(heatmap)[..., :3]
    verdict = "Flag for review: pneumonia suspected" if prob >= threshold else "No pneumonia flagged"
    label = f"{verdict}\nModel score {prob:.3f} (flag threshold {threshold:.3f}). Not a calibrated probability."
    return label, Image.fromarray((overlay * 255).astype(np.uint8))


examples = sorted(str(p) for p in (ROOT / "examples").glob("*.png"))

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Chest X-ray (frontal, child)"),
    outputs=[gr.Textbox(label="Model output"), gr.Image(label="Grad-CAM: where the model looked")],
    examples=examples or None,
    cache_examples=False,
    title="Paediatric chest X-ray pneumonia classifier (ResNet18)",
    description=(
        "**Research demo. Not for clinical use.** Trained on PneumoniaMNIST: children aged 1 to 5 from one "
        "hospital. It has not been tested anywhere else, and it will give an answer for any picture, "
        "including ones that are not X-rays. The threshold favours sensitivity, so expect false alarms. "
        "Do not upload images of real patients.\n\n"
        "The example file names say what the model gets right and wrong on them."),
)

if __name__ == "__main__":
    demo.launch()
