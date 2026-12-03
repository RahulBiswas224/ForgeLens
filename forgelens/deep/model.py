"""The CNN classifier (real versus forged) built on a pretrained backbone.

We use transfer learning: start from ImageNet weights and replace the last
layer with a single output. One logit goes through a sigmoid and gives the
probability that the image is forged.
"""
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms

from forgelens import config

log = logging.getLogger("forgelens")

SUPPORTED_ARCHS = ("efficientnet_b0", "resnet18")


def build_model(arch="efficientnet_b0", pretrained=True):
    """Create the network. Falls back to random weights if the download fails."""
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"arch must be one of {SUPPORTED_ARCHS}, got '{arch}'")

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        try:
            net = models.efficientnet_b0(weights=weights)
        except Exception as exc:
            log.warning("Could not load pretrained weights (%s). Using random weights.", exc)
            net = models.efficientnet_b0(weights=None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 1)
    else:
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            net = models.resnet18(weights=weights)
        except Exception as exc:
            log.warning("Could not load pretrained weights (%s). Using random weights.", exc)
            net = models.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 1)
    return net


def target_layer(model, arch):
    """The last convolutional block, which is where Grad-CAM looks."""
    if arch == "efficientnet_b0":
        return model.features[-1]
    return model.layer4[-1]


def get_transform(train=False):
    """Image transforms for the CNN.

    Resizing to a square does change the pixel statistics a little, which is
    a known trade-off for forensic work. We keep augmentation light on
    purpose: heavy blur or recompression would erase the traces we want the
    network to learn.
    """
    size = config.CNN_SIZE
    steps = [transforms.Resize((size, size))]
    if train:
        steps += [transforms.RandomHorizontalFlip(),
                  transforms.ColorJitter(brightness=0.1, contrast=0.1)]
    steps += [transforms.ToTensor(),
              transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)]
    return transforms.Compose(steps)


def save_checkpoint(model, arch, path, extra=None):
    """Save weights together with the architecture name so loading is automatic."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_checkpoint(path, device="cpu"):
    """Return (model in eval mode, arch name)."""
    ckpt = torch.load(path, map_location=device)
    arch = ckpt["arch"]
    model = build_model(arch, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), arch


class CnnDetector:
    """Thin wrapper that scores a single PIL image."""

    def __init__(self, model, arch, device="cpu"):
        self.model = model.to(device).eval()
        self.arch = arch
        self.device = device
        self.transform = get_transform(train=False)

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        model, arch = load_checkpoint(path, device)
        return cls(model, arch, device)

    def tensor(self, img):
        return self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)

    def predict(self, img):
        """Probability (0..1) that the image is forged."""
        with torch.no_grad():
            logit = self.model(self.tensor(img))
        return float(torch.sigmoid(logit).item())
