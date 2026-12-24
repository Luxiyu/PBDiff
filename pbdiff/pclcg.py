import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp


PCLCG_PRIOR_CHANNELS = 8
PCLCG_TRIGGER_ALIASES = {
    "dir_ray": "add",
    "gt_hard": "add",
    "uncertainty": "remove",
}


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


def normalization(channels: int) -> nn.Module:
    return GroupNorm32(32, channels)


def _normalize_score(score: float) -> float:
    score = float(score)
    if not np.isfinite(score):
        return 0.0
    return float(score / (1.0 + abs(score)))


def build_center_prior(height: int, width: int, sigma_ratio: float = 0.35) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = 0.5 * max(width - 1, 1)
    cy = 0.5 * max(height - 1, 1)
    sigma = max(1.0, float(sigma_ratio) * max(height, width))
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return np.exp(-0.5 * dist2 / (sigma ** 2)).astype(np.float32)


def build_correction_prior_patch_numpy(
    coarse_patch: np.ndarray,
    prob_patch: np.ndarray,
    trigger: str = "unknown",
    score: float = 0.0,
) -> np.ndarray:
    coarse = (np.asarray(coarse_patch, dtype=np.float32) > 0).astype(np.float32)
    prob = np.asarray(prob_patch, dtype=np.float32)
    prob = np.clip(prob, 0.0, 1.0)
    if coarse.shape != prob.shape:
        prob = cv2.resize(prob, (coarse.shape[1], coarse.shape[0]), interpolation=cv2.INTER_LINEAR)

    add_risk = (1.0 - coarse) * prob
    remove_risk = coarse * (1.0 - prob)
    uncertainty = 1.0 - np.abs(2.0 * prob - 1.0)
    disagreement = np.abs(coarse - prob)

    intent = PCLCG_TRIGGER_ALIASES.get(str(trigger), "neutral")
    add_intent_value = 1.0 if intent == "add" else 0.0
    remove_intent_value = 1.0 if intent == "remove" else 0.0
    add_intent = np.full_like(prob, add_intent_value, dtype=np.float32)
    remove_intent = np.full_like(prob, remove_intent_value, dtype=np.float32)
    score_map = np.full_like(prob, _normalize_score(score), dtype=np.float32)
    center_prior = build_center_prior(prob.shape[0], prob.shape[1])

    return np.stack(
        [
            add_risk,
            remove_risk,
            uncertainty,
            disagreement,
            add_intent,
            remove_intent,
            score_map,
            center_prior,
        ],
        axis=0,
    ).astype(np.float32)


def build_correction_prior_patch_tensor(
    coarse_patch: torch.Tensor,
    prob_patch: torch.Tensor,
    trigger: str = "unknown",
    score: float = 0.0,
) -> torch.Tensor:
    if coarse_patch.ndim != 4 or coarse_patch.shape[0] != 1:
        raise ValueError(f"coarse_patch must be [1, C, H, W], got {tuple(coarse_patch.shape)}")
    if prob_patch.ndim != 4 or prob_patch.shape[0] != 1:
        raise ValueError(f"prob_patch must be [1, C, H, W], got {tuple(prob_patch.shape)}")

    coarse = (coarse_patch[:, :1] >= 0.5).to(dtype=torch.float32)
    prob = prob_patch[:, :1].to(dtype=torch.float32).clamp(0.0, 1.0)
    if prob.shape[-2:] != coarse.shape[-2:]:
        prob = F.interpolate(prob, size=coarse.shape[-2:], mode="bilinear", align_corners=False)

    add_risk = (1.0 - coarse) * prob
    remove_risk = coarse * (1.0 - prob)
    uncertainty = 1.0 - torch.abs(2.0 * prob - 1.0)
    disagreement = torch.abs(coarse - prob)

    intent = PCLCG_TRIGGER_ALIASES.get(str(trigger), "neutral")
    add_intent = torch.full_like(prob, 1.0 if intent == "add" else 0.0)
    remove_intent = torch.full_like(prob, 1.0 if intent == "remove" else 0.0)
    score_map = torch.full_like(prob, _normalize_score(score))

    h, w = int(prob.shape[-2]), int(prob.shape[-1])
    center_np = build_center_prior(h, w)
    center_prior = torch.as_tensor(center_np, device=prob.device, dtype=prob.dtype).view(1, 1, h, w)

    prior = torch.cat(
        [
            add_risk,
            remove_risk,
            uncertainty,
            disagreement,
            add_intent,
            remove_intent,
            score_map,
            center_prior,
        ],
        dim=1,
    )
    return prior.to(dtype=coarse_patch.dtype)


class PCLCGBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        prior_channels: int = PCLCG_PRIOR_CHANNELS,
        strip_kernel: int = 9,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        strip_kernel = int(strip_kernel)
        if strip_kernel <= 1 or strip_kernel % 2 == 0:
            raise ValueError(f"strip_kernel must be an odd integer > 1, got {strip_kernel}")
        self.channels = int(channels)
        self.prior_channels = int(prior_channels)
        self.strip_kernel = strip_kernel
        self.use_checkpoint = bool(use_checkpoint)

        self.norm = normalization(channels)
        self.local_branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
        )
        self.strip_h = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, strip_kernel),
            padding=(0, strip_kernel // 2),
            groups=channels,
        )
        self.strip_v = nn.Conv2d(
            channels,
            channels,
            kernel_size=(strip_kernel, 1),
            padding=(strip_kernel // 2, 0),
            groups=channels,
        )
        self.strip_proj = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.GELU())
        self.high_branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
        )
        self.gate_encoder = nn.Sequential(
            nn.Conv2d(self.prior_channels, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 3, 1),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))
        self.gamma = nn.Parameter(torch.zeros(1))
        self.out_proj = nn.Conv2d(channels, channels, 1)

    def _forward_impl(self, x: torch.Tensor, correction_prior: torch.Tensor) -> torch.Tensor:
        if correction_prior is None:
            return x
        if correction_prior.shape[-2:] != x.shape[-2:]:
            correction_prior = F.interpolate(
                correction_prior.float(),
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).to(dtype=x.dtype)
        if correction_prior.shape[1] != self.prior_channels:
            raise ValueError(
                f"PCLCG expected {self.prior_channels} prior channels, got {correction_prior.shape[1]}"
            )

        h = self.norm(x)
        gates = self.gate_encoder(correction_prior.float()).to(dtype=x.dtype)
        g_local, g_strip, g_high = gates[:, 0:1], gates[:, 1:2], gates[:, 2:3]

        local_feat = self.local_branch(h)
        strip_feat = self.strip_proj(self.strip_h(h) + self.strip_v(h))
        high_raw = h - F.avg_pool2d(h, kernel_size=3, stride=1, padding=1)
        high_feat = self.high_branch(high_raw)

        delta = (
            self.alpha.to(dtype=x.dtype) * g_local * local_feat
            + self.beta.to(dtype=x.dtype) * g_strip * strip_feat
            + self.gamma.to(dtype=x.dtype) * g_high * high_feat
        )
        return x + self.out_proj(delta)

    def forward(self, x: torch.Tensor, correction_prior: torch.Tensor = None) -> torch.Tensor:
        if correction_prior is None:
            return x
        if self.use_checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, correction_prior, use_reentrant=False)
        return self._forward_impl(x, correction_prior)
