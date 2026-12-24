#!/usr/bin/env python3
"""Inference CLI for PBDiff (global structural prior -> residual proposals -> local Bernoulli refinement)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

from pbdiff.config import load_config
from pbdiff.global_estimator import GlobalEstimator, normalize_rgb
from pbdiff.local_refiner import LocalBernoulliRefiner
from pbdiff.proposal_generator import generate_patch_proposals

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PBDiff inference for UAV power-line segmentation.")
    parser.add_argument("--image", type=str, required=True, help="Input RGB image file or directory.")
    parser.add_argument("--refiner-ckpt", type=str, required=True, help="Checkpoint path for the local Bernoulli refiner.")
    parser.add_argument("--global-ckpt", type=str, default=None, help="Checkpoint path for the global estimator.")
    parser.add_argument("--coarse-mask", type=str, default=None, help="Precomputed coarse mask file or directory (used when --global-ckpt is omitted).")
    parser.add_argument("--prob-map", type=str, default=None, help="Precomputed probability map (.npy/.png) file or directory (used when --global-ckpt is omitted).")
    parser.add_argument("--config", type=str, default="configs/default.json", help="Path to inference JSON profile.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save refined binary masks.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Inference device (cuda / cpu).")
    parser.add_argument("--amp", action="store_true", help="Enable BF16 autocast during local refinement on CUDA.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible Bernoulli sampling.")
    parser.add_argument("--save-preview", action="store_true", help="Save red overlay previews alongside binary masks.")
    return parser.parse_args()


def _collect_images(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Input path does not exist: {path}")


def _resolve_companion(base: Path, stem: str, exts: tuple[str, ...]) -> Path:
    if base.is_file():
        return base
    for ext in exts:
        cand = base / f"{stem}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing companion file for stem '{stem}' in {base}")


def _load_prob_map(path: Path, size: int) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(str(path)).astype(np.float32)
    else:
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise ValueError(f"Failed to read probability map: {path}")
        arr = raw.astype(np.float32) / 255.0
    if arr.shape[:2] != (size, size):
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.clip(arr, 0.0, 1.0)


def _load_binary_mask(path: Path, size: int) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Failed to read coarse mask: {path}")
    if raw.shape[:2] != (size, size):
        raw = cv2.resize(raw, (size, size), interpolation=cv2.INTER_NEAREST)
    return (raw > 0).astype(np.uint8)


def _save_overlay(rgb: np.ndarray, mask: np.ndarray, out_path: Path) -> None:
    vis = rgb.astype(np.float32).copy()
    fg = mask > 0
    if fg.any():
        vis[fg] = 0.35 * vis[fg] + 0.65 * np.array([255.0, 0.0, 0.0], dtype=np.float32)
    cv2.imwrite(str(out_path), cv2.cvtColor(np.clip(vis, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    if args.global_ckpt is None and (args.coarse_mask is None or args.prob_map is None):
        raise ValueError("Provide either --global-ckpt or both --coarse-mask and --prob-map.")

    global_model = None
    if args.global_ckpt is not None:
        global_model = GlobalEstimator(
            encoder_name=cfg.global_estimator.encoder_name,
            encoder_weights=None,
            in_channels=cfg.global_estimator.in_channels,
            classes=cfg.global_estimator.classes,
        ).to(device).eval()
        global_model.load_checkpoint(args.global_ckpt, map_location=device)

    refiner = LocalBernoulliRefiner(cfg.local_refiner).to(device).eval()
    refiner.load_checkpoint(args.refiner_ckpt, map_location=device)

    out_dir = Path(args.output_dir)
    refined_dir = out_dir / "refined"
    refined_dir.mkdir(parents=True, exist_ok=True)
    coarse_dir = out_dir / "coarse"
    if global_model is not None:
        coarse_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    if args.save_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    images = _collect_images(Path(args.image))
    use_bf16 = bool(args.amp and device.type == "cuda")

    for img_path in images:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (cfg.image_size, cfg.image_size):
            rgb = cv2.resize(rgb, (cfg.image_size, cfg.image_size), interpolation=cv2.INTER_LINEAR)

        if global_model is not None:
            prob_map, coarse_mask = global_model.predict(rgb, device=device, threshold=cfg.coarse_threshold)
            cv2.imwrite(str(coarse_dir / f"{img_path.stem}.png"), coarse_mask * 255)
        else:
            coarse_mask = _load_binary_mask(_resolve_companion(Path(args.coarse_mask), img_path.stem, (".png", ".bmp", ".tif")), cfg.image_size)
            prob_map = _load_prob_map(_resolve_companion(Path(args.prob_map), img_path.stem, (".npy", ".png")), cfg.image_size)

        proposals = generate_patch_proposals(
            prob_map=prob_map,
            coarse_mask=coarse_mask,
            patch_size=cfg.proposal.patch_size,
            uncertainty_prob_min=cfg.proposal.uncertainty_prob_min,
            uncertainty_prob_max=cfg.proposal.uncertainty_prob_max,
            pre_nms_topk_per_branch=cfg.proposal.pre_nms_topk_per_branch,
            global_iou_thr=cfg.proposal.global_iou_thr,
            max_uncertainty_patches=cfg.proposal.max_uncertainty_patches,
            max_dir_ray_patches=cfg.proposal.max_dir_ray_patches,
            gt_mask=None,
            max_gt_hard_patches=0,
        )

        img_tensor = normalize_rgb(rgb).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            refined_mask = refiner.refine(img_tensor, coarse_mask, prob_map, proposals)

        cv2.imwrite(str(refined_dir / f"{img_path.stem}.png"), refined_mask * 255)
        if args.save_preview:
            _save_overlay(rgb, refined_mask, preview_dir / f"{img_path.stem}.png")

    print(f"Processed {len(images)} image(s). Refined masks saved to: {refined_dir}")


if __name__ == "__main__":
    main()
