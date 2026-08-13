"""
gradcam.py — Grad-CAM interpretability, the equivalent of the variance-check
step in the Monte Carlo decay project: don't just trust the accuracy number,
verify the model is attending to the actual lesion region rather than to
background water color, tank edges, or other spurious correlations.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
Networks via Gradient-based Localization", ICCV 2017.
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm

from data import get_transforms
from model import build_model


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # Global-average-pool the gradients over spatial dims -> channel weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


def overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.45):
    heatmap = mpl_cm.jet(cam)[:, :, :3]  # drop alpha channel
    image_np = np.array(image.resize(cam.shape[::-1])).astype(np.float32) / 255.0
    overlay = (1 - alpha) * image_np + alpha * heatmap
    return np.clip(overlay, 0, 1)


def run_gradcam(checkpoint_path: str, image_path: str, out_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]
    model = build_model(checkpoint["model_name"], len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state"])

    if checkpoint["model_name"] == "transfer":
        target_layer = model.backbone.features[-1]
    else:
        target_layer = model.features[-4]  # last conv block before pooling

    cam_engine = GradCAM(model, target_layer)

    image = Image.open(image_path).convert("RGB")
    transform = get_transforms(train=False)
    input_tensor = transform(image).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    cam, class_idx = cam_engine(input_tensor)
    overlay = overlay_heatmap(image, cam)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(overlay)
    axes[1].set_title(f"Grad-CAM: predicted '{class_names[class_idx]}'")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved Grad-CAM visualization to {out_path} (predicted: {class_names[class_idx]})")


def parse_args():
    p = argparse.ArgumentParser(description="Grad-CAM visualization for a single image")
    p.add_argument("--checkpoint", type=str, default="outputs/best_model.pt")
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--out", type=str, default="outputs/gradcam.png")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_gradcam(args.checkpoint, args.image, args.out)
