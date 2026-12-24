"""Training losses for PBDiff (global hybrid supervision and local LCC supervision)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(mask: torch.Tensor) -> torch.Tensor:
    vertical = -F.max_pool2d(-mask, kernel_size=(3, 1), stride=1, padding=(1, 0))
    horizontal = -F.max_pool2d(-mask, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.minimum(vertical, horizontal)


def _soft_dilate(mask: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)


def _soft_skeletonize(mask: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    mask = torch.clamp(mask, 0.0, 1.0)
    opened = _soft_dilate(_soft_erode(mask))
    skeleton = F.relu(mask - opened)
    for _ in range(max(0, int(iterations) - 1)):
        mask = _soft_erode(mask)
        opened = _soft_dilate(_soft_erode(mask))
        delta = F.relu(mask - opened)
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


class SoftClDiceLoss(nn.Module):
    """Hybrid soft-clDice loss using soft prediction skeletons and hard GT skeletons."""

    def __init__(self, iterations: int = 10, smooth: float = 1.0, skip_ratio: float = 1.5) -> None:
        super().__init__()
        self.iterations = int(iterations)
        self.smooth = float(smooth)
        self.skip_ratio = float(skip_ratio)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        skeleton_target: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        target = target.float()
        skeleton_target = skeleton_target.float()
        pred_skel = _soft_skeletonize(probs, iterations=self.iterations)

        dims = tuple(range(1, probs.ndim))
        t_prec = ((pred_skel * target).sum(dim=dims) + self.smooth) / (pred_skel.sum(dim=dims) + self.smooth)
        t_rec = ((skeleton_target * probs).sum(dim=dims) + self.smooth) / (skeleton_target.sum(dim=dims) + self.smooth)
        cldice = (2.0 * t_prec * t_rec + self.smooth) / (t_prec + t_rec + self.smooth)

        ratio = target.sum(dim=dims) / (skeleton_target.sum(dim=dims) + 1e-6)
        keep = (ratio >= self.skip_ratio).float().view(-1)
        loss = (1.0 - cldice) * keep
        return loss.sum() / keep.sum().clamp(min=1.0)


class GlobalHybridLoss(nn.Module):
    """Global supervision combining BCE, Dice, Focal, and gated hybrid soft-clDice."""

    def __init__(
        self,
        lambda_bce: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_focal: float = 1.0,
        focal_alpha: float = 0.90,
        focal_gamma: float = 2.0,
        lambda_cldice: float = 0.3,
        cldice_iterations: int = 10,
        cldice_skip_ratio: float = 1.5,
    ) -> None:
        super().__init__()
        self.lambda_bce = float(lambda_bce)
        self.lambda_dice = float(lambda_dice)
        self.lambda_focal = float(lambda_focal)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.lambda_cldice = float(lambda_cldice)
        self.cldice = SoftClDiceLoss(iterations=cldice_iterations, skip_ratio=cldice_skip_ratio)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        skeleton_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)

        probs = torch.sigmoid(logits)
        dims = tuple(range(1, probs.ndim))
        inter = (probs * target).sum(dim=dims)
        dice = (1.0 - (2.0 * inter + 1.0) / (probs.sum(dim=dims) + target.sum(dim=dims) + 1.0)).mean()

        bce_raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pt = torch.where(target > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(target > 0.5, self.focal_alpha, 1.0 - self.focal_alpha)
        focal = (alpha_t * ((1.0 - pt) ** self.focal_gamma) * bce_raw).mean()

        total = self.lambda_bce * bce + self.lambda_dice * dice + self.lambda_focal * focal
        if self.lambda_cldice > 0.0 and skeleton_target is not None:
            total = total + self.lambda_cldice * self.cldice(logits, target, skeleton_target)
        return total


class SobelTextureL1Loss(nn.Module):
    """Sobel gradient magnitude L1 loss over probability maps."""

    def __init__(self, eps: float = 1e-4) -> None:
        super().__init__()
        self.eps = float(eps)
        kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32) / 4.0
        ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32) / 4.0
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def _sobel(self, x: torch.Tensor) -> torch.Tensor:
        x = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + self.eps)

    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pred_tex = self._sobel(torch.sigmoid(pred_logits))
        tgt_tex = self._sobel(target.float())
        diff = torch.abs(pred_tex - tgt_tex) * mask
        denom = mask.sum().detach()
        if denom <= 0:
            return pred_logits.sum() * 0.0
        return diff.sum() / denom


class SkeletonRecallLoss(nn.Module):
    """Soft skeleton-recall loss along the local ground-truth skeleton tube."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, pred_logits: torch.Tensor, skeleton_tube: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(pred_logits)
        tube = (skeleton_tube > 0.5).float()
        num = (probs * tube).sum(dim=(1, 2, 3))
        den = tube.sum(dim=(1, 2, 3)) + self.eps
        return (1.0 - num / den).mean()


class LocalLCCLoss(nn.Module):
    """Local Correction Constraint (LCC) objective partitioning edit (E) and preserve (Q) zones."""

    def __init__(
        self,
        lambda_mask: float = 1.0,
        lambda_texture: float = 5.0,
        lambda_preserve: float = 1.0,
        lambda_skeleton: float = 0.5,
    ) -> None:
        super().__init__()
        self.lambda_mask = float(lambda_mask)
        self.lambda_texture = float(lambda_texture)
        self.lambda_preserve = float(lambda_preserve)
        self.lambda_skeleton = float(lambda_skeleton)
        self.texture_loss = SobelTextureL1Loss()
        self.skeleton_loss = SkeletonRecallLoss()

    @staticmethod
    def _masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        denom = mask.sum().detach()
        if denom <= 0:
            return logits.sum() * 0.0
        raw = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
        return (raw * mask).sum() / denom

    def forward(
        self,
        pred_logits: torch.Tensor,
        target: torch.Tensor,
        coarse_target: torch.Tensor,
        edit_zone: torch.Tensor,
        skeleton_tube: torch.Tensor,
    ) -> torch.Tensor:
        e_mask = (edit_zone > 0.5).float()
        q_mask = 1.0 - e_mask
        l_edit = self._masked_bce(pred_logits, target, e_mask)
        l_pres = self._masked_bce(pred_logits, coarse_target, q_mask)
        l_tex = self.texture_loss(pred_logits, target, e_mask)
        l_skel = self.skeleton_loss(pred_logits, skeleton_tube)
        return (
            self.lambda_mask * l_edit
            + self.lambda_preserve * l_pres
            + self.lambda_texture * l_tex
            + self.lambda_skeleton * l_skel
        )
