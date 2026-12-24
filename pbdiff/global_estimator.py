"""Global structural prior estimator (DPT with ViT-Base/Patch16 encoder)."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def normalize_rgb(rgb_uint8: np.ndarray) -> torch.Tensor:
    """Convert an HxWx3 RGB uint8 image into a normalized (1, 3, H, W) float32 tensor."""
    img = (rgb_uint8.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).contiguous()


class GlobalEstimator(nn.Module):
    """DPT-based full-image power-line estimator producing global priors (C, P)."""

    def __init__(
        self,
        encoder_name: str = "tu-vit_base_patch16_224.augreg_in21k",
        encoder_weights: str | None = None,
        in_channels: int = 3,
        classes: int = 1,
    ) -> None:
        super().__init__()
        import segmentation_models_pytorch as smp

        self.model = smp.DPT(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None,
            dynamic_img_size=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def load_checkpoint(self, checkpoint_path: str | Path, map_location: str | torch.device = "cpu") -> None:
        """Strictly load a global estimator checkpoint (strips optional DDP ``module.`` prefix)."""
        try:
            ckpt = torch.load(str(checkpoint_path), map_location=map_location, weights_only=False)
        except TypeError:
            ckpt = torch.load(str(checkpoint_path), map_location=map_location)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
        cleaned = OrderedDict(
            (k[7:] if k.startswith("module.") else k, v) for k, v in state_dict.items()
        )
        self.load_state_dict(cleaned, strict=True)

    @torch.no_grad()
    def predict(
        self,
        rgb_uint8: np.ndarray,
        device: torch.device,
        threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict foreground probability map P (float32, [0, 1]) and binary coarse mask C (uint8, {0, 1})."""
        tensor = normalize_rgb(rgb_uint8).to(device)
        logits = self.forward(tensor)
        prob_map = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
        coarse_mask = (prob_map >= float(threshold)).astype(np.uint8)
        return prob_map, coarse_mask
