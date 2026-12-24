"""Configuration schema and loader for PBDiff inference."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass
class GlobalEstimatorConfig:
    encoder_name: str = "tu-vit_base_patch16_224.augreg_in21k"
    in_channels: int = 3
    classes: int = 1


@dataclass
class ProposalConfig:
    patch_size: int = 64
    uncertainty_prob_min: float = 0.3
    uncertainty_prob_max: float = 0.7
    pre_nms_topk_per_branch: int = 256
    global_iou_thr: float = 0.2
    max_dir_ray_patches: int = 8
    max_uncertainty_patches: int = 16
    max_gt_hard_patches: int = 8


@dataclass
class LocalRefinerConfig:
    in_channels: int = 5
    model_channels: int = 128
    out_channels: int = 1
    num_res_blocks: int = 2
    channel_mult: Tuple[int, ...] = (1, 2, 4, 4)
    attention_strides: Tuple[int, ...] = (4, 8)
    attention_type: str = "pclcg"
    pclcg_prior_channels: int = 8
    pclcg_strip_kernel: int = 9
    num_timesteps: int = 6
    learn_time_embd: bool = True
    beta_start: float = 0.8
    beta_stop: float = 0.0
    batch_max: int = 1024


@dataclass
class PBDiffConfig:
    image_size: int = 512
    coarse_threshold: float = 0.5
    global_estimator: GlobalEstimatorConfig = field(default_factory=GlobalEstimatorConfig)
    proposal: ProposalConfig = field(default_factory=ProposalConfig)
    local_refiner: LocalRefinerConfig = field(default_factory=LocalRefinerConfig)


def load_config(path: str | Path) -> PBDiffConfig:
    """Load a JSON inference profile into a structured ``PBDiffConfig``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    ge = raw.get("global_estimator", {})
    pr = raw.get("proposal", {})
    lr = raw.get("local_refiner", {})
    return PBDiffConfig(
        image_size=int(raw.get("image_size", 512)),
        coarse_threshold=float(raw.get("coarse_threshold", 0.5)),
        global_estimator=GlobalEstimatorConfig(
            encoder_name=str(ge.get("encoder_name", "tu-vit_base_patch16_224.augreg_in21k")),
            in_channels=int(ge.get("in_channels", 3)),
            classes=int(ge.get("classes", 1)),
        ),
        proposal=ProposalConfig(
            patch_size=int(pr.get("patch_size", 64)),
            uncertainty_prob_min=float(pr.get("uncertainty_prob_min", 0.3)),
            uncertainty_prob_max=float(pr.get("uncertainty_prob_max", 0.7)),
            pre_nms_topk_per_branch=int(pr.get("pre_nms_topk_per_branch", 256)),
            global_iou_thr=float(pr.get("global_iou_thr", 0.2)),
            max_dir_ray_patches=int(pr.get("max_dir_ray_patches", 8)),
            max_uncertainty_patches=int(pr.get("max_uncertainty_patches", 16)),
            max_gt_hard_patches=int(pr.get("max_gt_hard_patches", 8)),
        ),
        local_refiner=LocalRefinerConfig(
            in_channels=int(lr.get("in_channels", 5)),
            model_channels=int(lr.get("model_channels", 128)),
            out_channels=int(lr.get("out_channels", 1)),
            num_res_blocks=int(lr.get("num_res_blocks", 2)),
            channel_mult=tuple(int(v) for v in lr.get("channel_mult", (1, 2, 4, 4))),
            attention_strides=tuple(int(v) for v in lr.get("attention_strides", (4, 8))),
            attention_type=str(lr.get("attention_type", "pclcg")),
            pclcg_prior_channels=int(lr.get("pclcg_prior_channels", 8)),
            pclcg_strip_kernel=int(lr.get("pclcg_strip_kernel", 9)),
            num_timesteps=int(lr.get("num_timesteps", 6)),
            learn_time_embd=bool(lr.get("learn_time_embd", True)),
            beta_start=float(lr.get("beta_start", 0.8)),
            beta_stop=float(lr.get("beta_stop", 0.0)),
            batch_max=int(lr.get("batch_max", 1024)),
        ),
    )
