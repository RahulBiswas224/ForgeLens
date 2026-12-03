"""Grad-CAM, written out by hand so it has no extra dependency.

Grad-CAM answers "which parts of the image pushed the network towards
'forged'?". We take the feature maps of the last convolutional block, weight
each map by how strongly the forged output depends on it, add them up and
keep the positive part. The result is a coarse heatmap.

Keep in mind it shows what influenced the model, not guaranteed ground truth.
"""
import cv2
import numpy as np
import torch


class GradCam:
    def __init__(self, model, layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.probability = None
        self._hook = layer.register_forward_hook(self._on_forward)

    def _on_forward(self, module, inputs, output):
        self.activations = output.detach()
        # The gradient only exists after backward(), so catch it with a tensor hook.
        output.register_hook(lambda grad: setattr(self, "gradients", grad.detach()))

    def close(self):
        self._hook.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def heatmap(self, x):
        """x: input tensor (1, 3, H, W). Returns a float array (h, w) scaled to 0..1."""
        self.model.zero_grad()
        with torch.enable_grad():
            logit = self.model(x)
            self.probability = float(torch.sigmoid(logit).item())
            logit.sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)       # one weight per channel
        cam = torch.relu((weights * self.activations).sum(dim=1))[0]
        cam = cam.cpu().numpy()
        cam -= cam.min()
        peak = cam.max()
        return cam / peak if peak > 0 else cam


def overlay_heatmap(rgb, cam, alpha=0.45):
    """Blend the heatmap over the image. rgb: uint8 (H, W, 3); cam: float (h, w) in 0..1."""
    h, w = rgb.shape[:2]
    cam_big = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    colour = cv2.applyColorMap((cam_big * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colour = cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 1 - alpha, colour, alpha, 0)


def cam_to_mask(cam, size, threshold=0.5):
    """Binary tamper mask (uint8 0/255) at the original image size (w, h)."""
    w, h = size
    cam_big = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = (cam_big >= threshold).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
