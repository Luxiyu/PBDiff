"""Lightweight datasets for training the global estimator and local Bernoulli refiner."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .global_estimator import normalize_rgb
from .pclcg import build_correction_prior_patch_map
from .proposal_generator import make_skeleton_tube
from .skeleton_utils import skeletonize_mask

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _find_image_files(img_dir: Path) -> List[Path]:
    return sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


class PowerLineImageDataset(Dataset):
    """Full-image RGB + binary mask dataset for training the global estimator."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        image_size: int = 512,
        augment: bool = False,
        compute_skeleton: bool = True,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = str(split)
        self.image_size = int(image_size)
        self.augment = bool(augment)
        self.compute_skeleton = bool(compute_skeleton)

        img_dir = self.data_root / "image" / self.split
        mask_dir = self.data_root / "mask" / self.split
        self.samples = []
        for img_path in _find_image_files(img_dir):
            mask_path = mask_dir / f"{img_path.stem}.png"
            if mask_path.is_file():
                self.samples.append((img_path, mask_path))
        if not self.samples:
            raise RuntimeError(f"No valid image-mask pairs found under {img_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        img_path, mask_path = self.samples[idx]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if rgb.shape[:2] != (self.image_size, self.image_size):
            rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[:2] != (self.image_size, self.image_size):
            mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask > 0).astype(np.uint8)

        if self.augment:
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                mask_bin = np.ascontiguousarray(mask_bin[:, ::-1])
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[::-1, :])
                mask_bin = np.ascontiguousarray(mask_bin[::-1, :])
            if random.random() < 0.5:
                k = random.randint(1, 3)
                rgb = np.ascontiguousarray(np.rot90(rgb, k))
                mask_bin = np.ascontiguousarray(np.rot90(mask_bin, k))

        skel = skeletonize_mask(mask_bin) if self.compute_skeleton else np.zeros_like(mask_bin)
        return {
            "image": normalize_rgb(rgb).squeeze(0),
            "mask": torch.from_numpy(mask_bin.astype(np.float32)).unsqueeze(0),
            "skeleton": torch.from_numpy(skel.astype(np.float32)).unsqueeze(0),
            "stem": img_path.stem,
        }


class LocalPatchRefinementDataset(Dataset):
    """Patch-level dataset for training the local Bernoulli refiner with PCLCG and LCC."""

    def __init__(
        self,
        data_root: str | Path,
        prior_root: str | Path,
        split: str = "train",
        image_size: int = 512,
        edit_dilate_radius: int = 2,
        skeleton_tube_radius: int = 1,
        augment: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        self.prior_root = Path(prior_root)
        self.split = str(split)
        self.image_size = int(image_size)
        self.edit_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * int(edit_dilate_radius) + 1, 2 * int(edit_dilate_radius) + 1)
        )
        self.skeleton_tube_radius = int(skeleton_tube_radius)
        self.augment = bool(augment)

        prop_file = self.prior_root / "proposals" / self.split / "proposals.json"
        if not prop_file.is_file():
            raise FileNotFoundError(f"Proposal metadata not found: {prop_file}")
        payload = json.loads(prop_file.read_text(encoding="utf-8"))

        img_dir = self.data_root / "image" / self.split
        mask_dir = self.data_root / "mask" / self.split
        coarse_dir = self.prior_root / "coarse" / self.split
        prob_dir = self.prior_root / "prob" / self.split

        img_lookup = {p.stem: p for p in _find_image_files(img_dir)}
        self.patches: List[Dict] = []
        for rec in payload.get("records", []):
            stem = str(rec["stem"])
            if stem not in img_lookup:
                continue
            gt_p = mask_dir / f"{stem}.png"
            coarse_p = coarse_dir / f"{stem}.png"
            prob_p = prob_dir / f"{stem}.npy"
            if not (gt_p.is_file() and coarse_p.is_file() and prob_p.is_file()):
                continue
            for prop in rec.get("proposals", []):
                box = prop.get("box", [])
                if len(box) != 4:
                    continue
                self.patches.append(
                    {
                        "stem": stem,
                        "img_path": img_lookup[stem],
                        "gt_path": gt_p,
                        "coarse_path": coarse_p,
                        "prob_path": prob_p,
                        "box": [int(v) for v in box],
                        "trigger": str(prop.get("trigger", "unknown")),
                        "score": float(prop.get("score", 0.0)),
                    }
                )
        if not self.patches:
            raise RuntimeError(f"No valid proposal patches found in {prop_file}")

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.patches[idx]
        x1, y1, x2, y2 = item["box"]

        rgb = cv2.cvtColor(cv2.imread(str(item["img_path"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(str(item["gt_path"]), cv2.IMREAD_GRAYSCALE)
        coarse = cv2.imread(str(item["coarse_path"]), cv2.IMREAD_GRAYSCALE)
        prob = np.load(str(item["prob_path"])).astype(np.float32)

        if rgb.shape[:2] != (self.image_size, self.image_size):
            rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        if gt.shape[:2] != (self.image_size, self.image_size):
            gt = cv2.resize(gt, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        if coarse.shape[:2] != (self.image_size, self.image_size):
            coarse = cv2.resize(coarse, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        if prob.shape[:2] != (self.image_size, self.image_size):
            prob = cv2.resize(prob, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

        p_rgb = rgb[y1:y2, x1:x2]
        p_gt = (gt[y1:y2, x1:x2] > 0).astype(np.uint8)
        p_coarse = (coarse[y1:y2, x1:x2] > 0).astype(np.uint8)
        p_prob = np.clip(prob[y1:y2, x1:x2], 0.0, 1.0)

        p_prior = build_correction_prior_patch_map(
            coarse_patch=p_coarse,
            prob_patch=p_prob,
            trigger=item["trigger"],
            score=item["score"],
        )
        p_tube = make_skeleton_tube(p_gt, radius=self.skeleton_tube_radius).astype(np.uint8)
        xor_err = np.bitwise_xor(p_gt, p_coarse).astype(np.uint8)
        p_edit = np.bitwise_or(cv2.dilate(xor_err, self.edit_kernel, iterations=1), p_tube).astype(np.uint8)

        if self.augment:
            if random.random() < 0.5:
                p_rgb = np.ascontiguousarray(p_rgb[:, ::-1])
                p_gt = np.ascontiguousarray(p_gt[:, ::-1])
                p_coarse = np.ascontiguousarray(p_coarse[:, ::-1])
                p_prob = np.ascontiguousarray(p_prob[:, ::-1])
                p_prior = np.ascontiguousarray(p_prior[:, :, ::-1])
                p_tube = np.ascontiguousarray(p_tube[:, ::-1])
                p_edit = np.ascontiguousarray(p_edit[:, ::-1])
            if random.random() < 0.5:
                p_rgb = np.ascontiguousarray(p_rgb[::-1, :])
                p_gt = np.ascontiguousarray(p_gt[::-1, :])
                p_coarse = np.ascontiguousarray(p_coarse[::-1, :])
                p_prob = np.ascontiguousarray(p_prob[::-1, :])
                p_prior = np.ascontiguousarray(p_prior[:, ::-1, :])
                p_tube = np.ascontiguousarray(p_tube[::-1, :])
                p_edit = np.ascontiguousarray(p_edit[::-1, :])
            if random.random() < 0.5:
                k = random.randint(1, 3)
                p_rgb = np.ascontiguousarray(np.rot90(p_rgb, k))
                p_gt = np.ascontiguousarray(np.rot90(p_gt, k))
                p_coarse = np.ascontiguousarray(np.rot90(p_coarse, k))
                p_prob = np.ascontiguousarray(np.rot90(p_prob, k))
                p_prior = np.ascontiguousarray(np.rot90(p_prior, k, axes=(1, 2)))
                p_tube = np.ascontiguousarray(np.rot90(p_tube, k))
                p_edit = np.ascontiguousarray(np.rot90(p_edit, k))

        return {
            "img": normalize_rgb(p_rgb).squeeze(0),
            "gt": torch.from_numpy(p_gt.astype(np.float32)).unsqueeze(0),
            "coarse": torch.from_numpy(p_coarse.astype(np.float32)).unsqueeze(0),
            "prob": torch.from_numpy(p_prob.astype(np.float32)).unsqueeze(0),
            "prior": torch.from_numpy(p_prior.astype(np.float32)),
            "skeleton_tube": torch.from_numpy(p_tube.astype(np.float32)).unsqueeze(0),
            "edit_zone": torch.from_numpy(p_edit.astype(np.float32)).unsqueeze(0),
        }
