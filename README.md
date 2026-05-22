# CHAR — Milestone 3: Sim-to-Real Transfer

## 1. Problem

Milestone 3 introduces **real-world driving data** (`val_real`, `test_public_real`). The key challenges compared to Milestone 2:
- No depth or semantic annotations available in real data -> auxiliary losses disabled
- Visual domain gap between simulated nuPlan and real images (lighting, texture, camera characteristics)
- Limited real training data (~900 samples in val_real)

## 2. Architecture
![Pipeline_m3](assets/M3_scheme_pipeline.png)

`CHAR` is reused as-is, with auxiliary heads disabled:
- EfficientNet-B0 backbone (pretrained weights from M2)
- Bidirectional GRU + Temporal Attention
- Command embedding + Fusion MLP
- MLP trajectory decoder (no depth/semantic heads)

## 3. Strategies Evaluated

### Strategy A — Zero-shot Baseline
Load the M2 checkpoint and run inference directly on `test_public_real` with no additional training. Tests whether M2 features transfer to real data without any fine-tuning.

### Strategy B — Fine-tuning on val_real
Load M2 weights (`strict=False` to skip aux decoder keys), fine-tune on `val_real` only (90/10 split) with a very small LR (`1e-5`). Applies real-data augmentation (color jitter, gaussian blur, grayscale, flip) to bridge the visual gap.

### Strategy C — Mixed Training (best result)
Train from scratch combining **5,000 simulated samples + real val_real samples** (90% train / 10% val split). Simulated data uses the full M2 augmentation pipeline; real data gets a dedicated augmentation pipeline. Validates on held-out real samples.

## 4. Augmentation for Real Data

Since `M3Dataset` only augments simulated data, a `RealAugDataset` wrapper applies augmentation to real samples during training:

| Augmentation | Probability | Details |
|---|---|---|
| Color jitter | 80% | brightness/contrast/saturation ±0.4, hue ±0.15 |
| Gaussian blur | 30% | kernel=5, σ∈[0.1, 2.0] |
| Random grayscale | 15% | removes color information |
| Gaussian noise | 30% | σ=0.04 |
| Horizontal flip | per `augment_prob` | + command swap + trajectory mirror |

## 5. Results

| Strategy | Val ADE (real) | Kaggle ADE | Notes |
|---|---|---|---|
| A — Baseline (no training) | — | — | Direct M2 inference |
| B — Fine-tune on val_real | — | — | LR=1e-5, 30 epochs |
| C — Mixed (150 epochs, 10% val split) | 1.4182 | **1.43** | Best result |
| C — Mixed + smoothed checkpoint selection | 1.3787 | 1.53 | Overfit to noisy val |
| C — Mixed + 20% val split | 1.33 | 1.58 | More overfitting |
| C — Mixed + dropout=0.25 | — | 1.60 | Too much regularization |
| C — Mixed + augment_prob=0.9 | — | 1.58 | Augmentation too aggressive |

## 6. Key Findings

- **Mixed training outperforms fine-tuning** — adding simulated data as a regularizer prevents overfitting to the small real dataset
- **Validation noise is a major issue** — with only ~90 real validation samples (10%), val ADE oscillates ±0.3–0.5 between epochs, making checkpoint selection unreliable. Using **smoothed validation** (5-epoch rolling average) partially mitigates this.
- **More epochs ≠ better Kaggle** — 200 epochs gave val ADE 1.33 but Kaggle 1.58 (overfitting), while 150 epochs gave val ADE 1.42 and Kaggle **1.43**
- **Aggressive augmentation hurts** — increasing `augment_prob` to 0.9 and `color_jitter` to 0.6 degraded Kaggle performance; 0.7 with moderate values was optimal
- **The best checkpoint is not always the minimum val ADE** — due to the small validation set, minimum instantaneous val ADE is often achieved on a "lucky" batch

## 7. How to Run

**Baseline (no training):**
```bash
python src/eval_m3_baseline.py \
  --ckpt checkpoints/v2/best_v2.pth \
  --test_dir data/test_public_real \
  --output submissions/submission_phase3_baseline.csv
```

**Fine-tuning:**
```bash
python src/train_m3_finetune.py \
  --ckpt    checkpoints/v2/best_v2.pth \
  --val_dir data/val_real \
  --test_dir data/test_public_real \
  --epochs 30 --lr 1e-5
```

**Mixed training (best):**
```bash
python src/train_m3_mixed.py \
  --train_dir data/train \
  --val_dir   data/val_real \
  --test_dir  data/test_public_real \
  --epochs 150 --lr 5e-4 --augment_prob 0.7 --dropout 0.1
```

## 8. Authors

- Tomas Garate Anderegg & Jules Streit
- EPFL — Deep Learning for Autonomous Vehicles (DLAV)
