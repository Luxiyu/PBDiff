#!/usr/bin/env python3
"""Minimal training CLI for the PBDiff local Bernoulli diffusion refiner."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from pbdiff.config import load_config
from pbdiff.datasets import LocalPatchRefinementDataset
from pbdiff.local_refiner import LocalBernoulliRefiner
from pbdiff.losses import LocalLCCLoss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the PBDiff local Bernoulli refiner on exported proposal patches.")
    parser.add_argument("--data-root", type=str, required=True, help="Dataset directory containing image/{train,val} and mask/{train,val}.")
    parser.add_argument("--prior-root", type=str, required=True, help="Directory exported by train_global.py --export-priors.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save refiner checkpoints.")
    parser.add_argument("--config", type=str, default="configs/default.json", help="Path to JSON profile.")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Patch batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument("--amp", action="store_true", help="Enable BF16 autocast on CUDA.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


@torch.no_grad()
def evaluate(model: LocalBernoulliRefiner, loader: DataLoader, device: torch.device, use_bf16: bool) -> float:
    model.eval()
    tp = fp = fn = 0
    indices = list(range(model.num_timesteps))[::-1]
    for batch in loader:
        img = batch["img"].to(device)
        gt = batch["gt"].to(device) > 0.5
        x_last = batch["coarse"].to(device)
        prob = batch["prob"].to(device)
        prior = batch["prior"].to(device)

        x = x_last
        cur_fine = torch.zeros_like(x_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for step_idx in indices:
                logits, cur_fine = model._p_sample_step(img, x, cur_fine, prob, prior, step_idx)
                if step_idx == indices[-1]:
                    x = logits.sigmoid()
                else:
                    fine_map = (torch.rand_like(x) < cur_fine).float()
                    x = (logits >= 0).float() * fine_map + x_last * (1.0 - fine_map)

        preds = x >= 0.5
        tp += int((preds & gt).sum().item())
        fp += int((preds & ~gt).sum().item())
        fn += int((~preds & gt).sum().item())
    return tp / max(1, tp + fp + fn)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(args.amp and device.type == "cuda")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = LocalPatchRefinementDataset(args.data_root, args.prior_root, split="train", image_size=cfg.image_size, augment=True)
    val_ds = LocalPatchRefinementDataset(args.data_root, args.prior_root, split="val", image_size=cfg.image_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = LocalBernoulliRefiner(cfg.local_refiner).to(device)
    criterion = LocalLCCLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_iou = -1.0
    best_ckpt = out_dir / "best_refiner.pth"
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            img = batch["img"].to(device)
            gt = batch["gt"].to(device)
            coarse = batch["coarse"].to(device)
            prob = batch["prob"].to(device)
            prior = batch["prior"].to(device)
            tube = batch["skeleton_tube"].to(device)
            edit_zone = batch["edit_zone"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model.forward_train_step(img, gt, coarse, prob, prior)
                loss = criterion(logits, gt, coarse, edit_zone, tube)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * img.shape[0]
        scheduler.step()

        val_iou = evaluate(model, val_loader, device, use_bf16)
        avg_loss = running_loss / len(train_ds)
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | train_loss={avg_loss:.4f} | val_patch_iou={val_iou * 100:.2f}%")
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save({"epoch": epoch, "val_patch_iou": best_iou, "model_state_dict": model.state_dict()}, str(best_ckpt))

    print(f"Training finished. Best val_patch_iou={best_iou * 100:.2f}% saved to {best_ckpt}")


if __name__ == "__main__":
    main()
