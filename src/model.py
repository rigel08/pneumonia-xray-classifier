"""The models: ImageNet-pretrained CNNs with a new one-output head."""
import torch
from torch import nn
from torchvision import models

ARCHITECTURES = ["resnet18", "efficientnet_b0"]


def build_model(arch: str = "resnet18", pretrained: bool = True) -> nn.Module:
    """Returns a CNN whose single output is the logit for "pneumonia".
    sigmoid(logit) = predicted probability of pneumonia."""
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        # Replace the 1000-class ImageNet head with a single output.
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        # EfficientNet's head is Sequential(Dropout, Linear); swap the Linear.
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    else:
        raise ValueError(f"Unknown architecture {arch!r}, choose from {ARCHITECTURES}")
    return model


def gradcam_layer(model: nn.Module, arch: str) -> nn.Module:
    """The last convolutional block, where Grad-CAM reads activations and gradients."""
    return model.layer4 if arch == "resnet18" else model.features[-1]


def get_device() -> torch.device:
    """Apple-silicon GPU (MPS) on a Mac, CUDA on Colab, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_checkpoint(path: str, device: torch.device):
    """Returns (model in eval mode, checkpoint dict with metadata such as image_size)."""
    checkpoint = torch.load(path, map_location=device)
    model = build_model(checkpoint.get("arch", "resnet18"), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint
