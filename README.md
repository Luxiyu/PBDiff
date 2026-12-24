# PBDiff

Official PyTorch implementation of **Residual-Error-Aware Local Bernoulli Diffusion for Power-Line Segmentation in UAV Imagery**.

PBDiff formulates UAV power-line segmentation as sparse residual refinement under a global structural prior:

1. **Global Estimator** (`pbdiff/global_estimator.py`): DPT segmenter with a ViT-Base/Patch16 encoder supervised by region losses and gated hybrid soft-clDice (`pbdiff/losses.py`) to produce foreground probabilities $P$ and binary coarse masks $C$.
2. **Residual Proposal Generator** (`pbdiff/proposal_generator.py`): combines directional wire continuation (D-branch), prediction uncertainty (U-branch), and training-only hard-miss sampling (H-branch) with priority-ordered NMS.
3. **Local Bernoulli Refiner** (`pbdiff/local_refiner.py`): performs discrete pixel-space Bernoulli denoising ($T=6$) modulated by the Proposal-Conditioned Line Correction Gate (`pbdiff/pclcg.py`) and regularized by the Local Correction Constraint (`pbdiff/losses.py`).

## Installation

```bash
conda create -n pbdiff python=3.10 -y
conda activate pbdiff
pip install -r requirements.txt
```

Install the PyTorch build matching your CUDA version before or alongside the remaining packages.

## Data Preparation

Datasets are not bundled in this repository. Organize each dataset as binary foreground masks (`0` background, non-zero foreground):

```text
data/<DATASET>/
├── image/{train,val,test}/*.jpg
└── mask/{train,val,test}/*.png
```

## Training

### 1. Train the Global Estimator and Export Priors / Proposals

```bash
python train_global.py \
  --data-root data/<DATASET> \
  --output-dir outputs/global \
  --config configs/default.json \
  --amp \
  --export-priors
```

This saves `outputs/global/best_global.pth` and exports coarse masks, probability maps, and proposal metadata under `outputs/global/priors/`.

### 2. Train the Local Bernoulli Refiner

```bash
python train_refiner.py \
  --data-root data/<DATASET> \
  --prior-root outputs/global/priors \
  --output-dir outputs/refiner \
  --config configs/default.json \
  --amp
```

## Inference

### End-to-End Inference

```bash
python infer.py \
  --image /path/to/image_or_dir \
  --global-ckpt outputs/global/best_global.pth \
  --refiner-ckpt outputs/refiner/best_refiner.pth \
  --config configs/default.json \
  --output-dir outputs/infer \
  --amp
```

### Local Refinement From Precomputed Priors

```bash
python infer.py \
  --image /path/to/image_or_dir \
  --coarse-mask /path/to/coarse_mask_or_dir \
  --prob-map /path/to/prob_map_or_dir \
  --refiner-ckpt outputs/refiner/best_refiner.pth \
  --config configs/default.json \
  --output-dir outputs/infer \
  --amp
```

Add `--save-preview` to write RGB overlays alongside binary masks (`outputs/infer/refined/`).

## Repository Layout

```text
configs/
  default.json               # Paper-aligned training and inference profile
train_global.py              # Global estimator training and prior/proposal export CLI
train_refiner.py             # Local Bernoulli refiner training CLI
infer.py                     # Unified end-to-end and local-refinement inference CLI
pbdiff/
  config.py                  # Structured configuration loader
  datasets.py                # Full-image and local patch refinement datasets
  losses.py                  # Global hybrid soft-clDice and local LCC losses
  global_estimator.py        # DPT (ViT-Base/Patch16) global estimator
  proposal_generator.py      # Residual-error-aware D/U/H proposal localization
  skeleton_utils.py          # Adaptive hard skeletonization utility
  pclcg.py                   # Proposal-Conditioned Line Correction Gate and 8-ch prior
  denoise_unet.py            # Local discrete Bernoulli denoising U-Net
  local_refiner.py           # Forward corruption, reverse sampling, and compositing
```

## Acknowledgement

Built upon [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models_pytorch), [SegRefiner](https://github.com/MengyuWang809/SegRefiner), and [improved-diffusion](https://github.com/openai/improved-diffusion).
