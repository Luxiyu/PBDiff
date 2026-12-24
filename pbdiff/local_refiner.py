"""Error-conditioned local Bernoulli diffusion refiner (inference engine)."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import LocalRefinerConfig
from .denoise_unet import DenoiseUNet
from .pclcg import build_correction_prior_patch_tensor


class LocalBernoulliRefiner(nn.Module):
    """Local pixel-space discrete Bernoulli refiner with PCLCG modulation."""

    def __init__(self, cfg: LocalRefinerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_timesteps = int(cfg.num_timesteps)
        self.batch_max = int(cfg.batch_max)

        self.denoise_model = DenoiseUNet(
            in_channels=int(cfg.in_channels),
            model_channels=int(cfg.model_channels),
            out_channels=int(cfg.out_channels),
            num_res_blocks=int(cfg.num_res_blocks),
            attention_strides=tuple(cfg.attention_strides),
            channel_mult=tuple(cfg.channel_mult),
            num_timesteps=self.num_timesteps,
            learn_time_embd=bool(cfg.learn_time_embd),
            attention_type=str(cfg.attention_type),
            pclcg_prior_channels=int(cfg.pclcg_prior_channels),
            pclcg_strip_kernel=int(cfg.pclcg_strip_kernel),
        )
        self._init_schedule(float(cfg.beta_start), float(cfg.beta_stop), self.num_timesteps)

    def _init_schedule(self, beta_start: float, beta_stop: float, num_timesteps: int) -> None:
        self._betas_cumprod_np = np.linspace(beta_start, beta_stop, num_timesteps)
        self.betas_cumprod_prev = np.insert(self._betas_cumprod_np[:-1], 0, 1.0)
        self._betas_cumprod_cache: torch.Tensor | None = None

    def q_sample(self, x_start: torch.Tensor, x_last: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """One-step forward discrete Bernoulli corruption between GT (x_start) and coarse mask (x_last)."""
        if self._betas_cumprod_cache is None or self._betas_cumprod_cache.device != x_start.device:
            self._betas_cumprod_cache = torch.from_numpy(self._betas_cumprod_np).to(
                device=x_start.device, dtype=x_start.dtype
            )
        probs = self._betas_cumprod_cache[t].view(-1, 1, 1, 1)
        mask = (torch.rand_like(x_start) < probs).to(x_start.dtype)
        return mask * x_start + (1.0 - mask) * x_last

    def forward_train_step(
        self,
        img: torch.Tensor,
        gt: torch.Tensor,
        coarse: torch.Tensor,
        prob: torch.Tensor,
        correction_prior: torch.Tensor,
    ) -> torch.Tensor:
        """Run one random-timestep denoising forward pass for local refiner training."""
        t = torch.randint(0, self.num_timesteps, (img.shape[0],), device=img.device)
        x_t = self.q_sample(gt, coarse, t)
        model_input = torch.cat((img, x_t, prob), dim=1)
        return self.denoise_model(
            model_input,
            t,
            correction_prior=correction_prior,
            return_features=False,
        )

    def load_checkpoint(self, checkpoint_path: str | Path, map_location: str | torch.device = "cpu") -> None:
        """Strictly load a trained local refiner checkpoint."""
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
        cleaned = OrderedDict()
        for k, v in state_dict.items():
            key = k[7:] if k.startswith("module.") else k
            if key.startswith("loss_"):
                continue
            cleaned[key] = v
        self.load_state_dict(cleaned, strict=True)

    @staticmethod
    def _crop_patches(
        img: torch.Tensor,
        coarse_mask: torch.Tensor,
        prob_map: torch.Tensor,
        proposals: Sequence[Dict],
    ) -> Tuple[torch.Tensor | None, ...]:
        patch_imgs, patch_masks, patch_probs, patch_priors, coors = [], [], [], [], []
        for proposal in proposals:
            box = proposal.get("box", [])
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in box[:4]]
            if x2 <= x1 or y2 <= y1:
                continue
            p_img = img[:, :, y1:y2, x1:x2]
            p_mask = (coarse_mask[:, :, y1:y2, x1:x2] >= 0.5).float()
            p_prob = prob_map[:, :, y1:y2, x1:x2]
            p_prior = build_correction_prior_patch_tensor(
                coarse_patch=p_mask,
                prob_patch=p_prob,
                trigger=str(proposal.get("trigger", "unknown")),
                score=float(proposal.get("score", 0.0)),
            )
            patch_imgs.append(p_img)
            patch_masks.append(p_mask)
            patch_probs.append(p_prob)
            patch_priors.append(p_prior)
            coors.append((x1, y1, x2, y2))

        if not patch_imgs:
            return None, None, None, None, []
        return (
            torch.cat(patch_imgs, dim=0),
            torch.cat(patch_masks, dim=0),
            torch.cat(patch_probs, dim=0),
            torch.cat(patch_priors, dim=0),
            coors,
        )

    @staticmethod
    def _paste_patches(
        local_masks: torch.Tensor,
        coarse_mask: torch.Tensor,
        coors: Sequence[Tuple[int, int, int, int]],
    ) -> torch.Tensor:
        base = coarse_mask.squeeze(0).squeeze(0)
        accum = torch.zeros_like(base)
        weight = torch.zeros_like(base)
        for patch_mask, (x1, y1, x2, y2) in zip(local_masks.squeeze(1), coors):
            accum[y1:y2, x1:x2] += patch_mask
            weight[y1:y2, x1:x2] += 1.0
        refined_area = (weight > 0).float()
        weight = torch.clamp(weight, min=1.0)
        averaged = (accum / weight >= 0.5).float()
        return refined_area * averaged + (1.0 - refined_area) * base

    def _p_sample_step(
        self,
        img: torch.Tensor,
        x: torch.Tensor,
        cur_fine_probs: torch.Tensor,
        prob_input: torch.Tensor,
        correction_prior: torch.Tensor,
        step_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.full((x.shape[0],), int(step_idx), dtype=torch.long, device=x.device)
        model_input = torch.cat((img, x, prob_input), dim=1)
        pred_logits = self.denoise_model(
            model_input,
            t,
            correction_prior=correction_prior,
            return_features=False,
        )
        conf = 2.0 * torch.abs(pred_logits.sigmoid() - 0.5)
        beta_cumprod = self._betas_cumprod_np[step_idx]
        beta_cumprod_prev = self.betas_cumprod_prev[step_idx]
        p_c_to_f = conf * (beta_cumprod_prev - beta_cumprod) / (1.0 - conf * beta_cumprod)
        cur_fine_probs = cur_fine_probs + (1.0 - cur_fine_probs) * p_c_to_f
        return pred_logits, cur_fine_probs

    @torch.no_grad()
    def refine(
        self,
        img_tensor: torch.Tensor,
        coarse_mask: np.ndarray,
        prob_map: np.ndarray,
        proposals: Sequence[Dict],
    ) -> np.ndarray:
        """Refine selected local proposal patches and composite them back onto the coarse mask."""
        device = img_tensor.device
        ori_mask = torch.from_numpy((coarse_mask > 0).astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)
        ori_prob = torch.from_numpy(prob_map.astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)

        patch_imgs, patch_masks, patch_probs, patch_priors, coors = self._crop_patches(
            img=img_tensor,
            coarse_mask=ori_mask,
            prob_map=ori_prob,
            proposals=proposals,
        )
        if patch_imgs is None:
            return (coarse_mask > 0).astype(np.uint8)

        indices: List[int] = list(range(self.num_timesteps))[::-1]
        num_patches = int(patch_imgs.shape[0])
        step_size = num_patches if (self.batch_max <= 0 or num_patches <= self.batch_max) else self.batch_max

        refined_batches = []
        for start in range(0, num_patches, step_size):
            end = min(num_patches, start + step_size)
            x_last = patch_masks[start:end]
            p_img = patch_imgs[start:end]
            p_prob = patch_probs[start:end]
            p_prior = patch_priors[start:end]

            x = x_last
            cur_fine_probs = torch.zeros_like(x_last)
            for step_idx in indices:
                logits, cur_fine_probs = self._p_sample_step(
                    img=p_img,
                    x=x,
                    cur_fine_probs=cur_fine_probs,
                    prob_input=p_prob,
                    correction_prior=p_prior,
                    step_idx=step_idx,
                )
                if step_idx == indices[-1]:
                    x = logits.sigmoid()
                else:
                    sample_noise = torch.rand_like(x)
                    fine_map = (sample_noise < cur_fine_probs).float()
                    pred_x0 = (logits >= 0).float()
                    x = pred_x0 * fine_map + x_last * (1.0 - fine_map)
            refined_batches.append(x)

        local_masks = torch.cat(refined_batches, dim=0)
        composited = self._paste_patches(local_masks, ori_mask, coors)
        return (composited.detach().cpu().numpy() >= 0.5).astype(np.uint8)
