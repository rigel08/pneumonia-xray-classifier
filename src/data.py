"""Loading PneumoniaMNIST and turning images into tensors the model can use."""
import os

import numpy as np
from medmnist import PneumoniaMNIST
from torch.utils.data import DataLoader
from torchvision import transforms

DATA_DIR = "data"
CLASS_NAMES = ["normal", "pneumonia"]  # label 0 = normal, label 1 = pneumonia

# ResNet18 was pretrained on ImageNet, which was normalised with these values.
# Using the same numbers keeps our inputs in the range the pretrained weights expect.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool):
    """Image -> normalised 3-channel tensor. Training also gets mild augmentation."""
    steps = [transforms.Grayscale(num_output_channels=3)]  # X-rays are 1 channel; ResNet wants 3
    if train:
        # Small rotations/shifts/zooms mimic how patients are positioned differently.
        # No horizontal flip: it would put the heart on the wrong side, which is not a
        # realistic chest X-ray.
        steps.append(transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)))
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


def get_dataset(split: str, size: int = 224, augment: bool = False, transform="default"):
    """split is 'train', 'val' or 'test'. Downloads the data the first time (no account needed)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if transform == "default":
        transform = get_transforms(train=augment)
    return PneumoniaMNIST(split=split, size=size, download=True, root=DATA_DIR, transform=transform)


def get_loader(split: str, size: int = 224, batch_size: int = 32):
    """Only the training split is shuffled and augmented."""
    is_train = split == "train"
    dataset = get_dataset(split, size=size, augment=is_train)
    return DataLoader(dataset, batch_size=batch_size, shuffle=is_train, num_workers=0)


def class_counts(dataset):
    """Returns (number of normal images, number of pneumonia images)."""
    labels = np.asarray(dataset.labels).ravel()
    n_pneumonia = int(labels.sum())
    return len(labels) - n_pneumonia, n_pneumonia
