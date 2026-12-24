#!/usr/bin/env python3
"""Minimal training and prior-export CLI for the PBDiff global structural estimator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from pbdiff.config import load_config
from pbdiff.datasets import PowerLineImageDataset
from pbdiff.global_estimator import GlobalEstimator
from pbdiff.losses import GlobalHybridLoss
from pbdiff.proposal_generator import generate_patch_proposals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the PBDiff global estimator and optionally export priors/proposals.")
    parser.add_argument("--data-root", type=str, required=True, help="Dataset directory containing image/{train,val,test} and mask/{train,val,test}.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save checkpoints and exported priors.")
    parser.add_argument("--config", type=str, default="configs/default.json", help="Path to JSON profile.")
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--encoder-weights", type=str, default="augreg_in21k", help="Pretrained ViT weights identifier (or 'none').")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument("--amp", action="store_true", help="Enable BF16 autocast on CUDA.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--export-priors", action="store_true", help="Export coarse masks, probability maps, and proposals after training.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Existing global checkpoint (skip training when combined with --export-priors).")
    return parser.parse_args()


@torch.no_grad()
def evaluate(model: GlobalEstimator, loader: DataLoader, device: torch.device, threshold: float) -> float:
    model.eval()
    tp = fp = fn = 0
    for batch in loader:
        imgs = batch["image"].to(device)
        masks = batch["mask"].to(device) > 0.5
        preds = torch.sigmoid(model(imgs)) >= threshold
        tp += int((preds & masks).sum().item())
        fp += int((preds & ~masks).sum().item())
        fn += int((~preds & masks).sum().item())
    return tp / max(1, tp + fp + fn)


@torch.no_grad()
def export_priors_and_proposals(
    model: GlobalEstimator,
    data_root: Path,
    prior_root: Path,
    cfg,
    device: torch.device,
) -> None:
    model.eval()
    for split in ("train", "val", "test"):
        img_dir = data_root / "image" / split
        if not img_dir.is_dir():
            continue
        ds = PowerLineImageDataset(data_root, split=split, image_size=cfg.image_size, augment=False, compute_skeleton=False)
        coarse_dir = prior_root / "coarse" / split
        prob_dir = prior_root / "prob" / split
        prop_dir = prior_root / "proposals" / split
        coarse_dir.mkdir(parents=True, exist_ok=True)
        prob_dir.mkdir(parents=True, exist_ok=True)
        prop_dir.mkdir(parents=True, exist_ok=True)

        records = []
        for idx in range(len(ds)):
            sample = ds[idx]
            stem = str(sample["stem"])
            img = sample["image"].unsqueeze(0).to(device)
            gt = (sample["mask"].squeeze(0).numpy() > 0.5).astype(np.uint8)

            prob_map = torch.sigmoid(model(img))[0, 0].cpu().numpy().astype(np.float32)
            coarse_mask = (prob_map >= cfg.coarse_threshold).astype(np.uint8)

            cv2.imwrite(str(coarse_dir / f"{stem}.png"), coarse_mask * 255)
            np.save(str(prob_dir / f"{stem}.npy"), prob_map)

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
                gt_mask=gt if split == "train" else None,
                max_gt_hard_patches=cfg.proposal.max_gt_hard_patches if split == "train" else 0,
            )
            records.append({"stem": stem, "proposals": proposals})

        (prop_dir / "proposals.json").write_text(
            json.dumps({"split": split, "patch_size": cfg.proposal.patch_size, "records": records}, indent=2),
            encoding="utf-8",
        )
        print(f"[export] split={split}: {len(records)} images saved under {prior_root}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_weights = None if str(args.encoder_weights).lower() == "none" else args.encoder_weights

    model = GlobalEstimator(
        encoder_name=cfg.global_estimator.encoder_name,
        encoder_weights=None if args.checkpoint else enc_weights,
        in_channels=cfg.global_estimator.in_channels,
        classes=cfg.global_estimator.classes,
    ).to(device)

    best_ckpt = out_dir / "best_global.pth"
    if args.checkpoint is not None:
        model.load_checkpoint(args.checkpoint, map_location=device)
    else:
        train_ds = PowerLineImageDataset(args.data_root, split="train", image_size=cfg.image_size, augment=True, compute_skeleton=True)
        val_ds = PowerLineImageDataset(args.data_root, split="val", image_size=cfg.image_size, augment=False, compute_skeleton=False)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

        criterion = GlobalHybridLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
        use_bf16 = bool(args.amp and device.type == "cuda")

        best_iou = -1.0
        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            for batch in train_loader:
                imgs = batch["image"].to(device)
                masks = batch["mask"].to(device)
                skels = batch["skeleton"].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(imgs)
                    loss = criterion(logits, masks, skels)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * imgs.shape[0]
            scheduler.step()

            val_iou = evaluate(model, val_loader, device, cfg.coarse_threshold)
            avg_loss = running_loss / len(train_ds)
            print(f"Epoch {epoch:03d}/{args.epochs:03d} | train_loss={avg_loss:.4f} | val_iou={val_iou * 100:.2f}%")
            if val_iou > best_iou:
                best_iou = val_iou
                torch.save({"epoch": epoch, "val_iou": best_iou, "model_state_dict": model.state_dict()}, str(best_ckpt))

        model.load_checkpoint(best_ckpt, map_location=device)
        print(f"Training finished. Best val_iou={best_iou * 100:.2f}% saved to {best_ckpt}")

    if args.export_priors:
        export_priors_and_proposals(model, Path(args.data_root), out_dir / "priors", cfg, device)


if __name__ == "__main__":
    main()
