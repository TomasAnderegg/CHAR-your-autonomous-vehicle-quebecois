# CHAR: End-to-End Autonomous Driving Trajectory Prediction

## 1. Introduction

End-to-end planning for autonomous driving aims to directly map raw sensor inputs to driving decisions, bypassing explicit intermediate representations (detection, tracking, prediction). This paradigm simplifies system design and allows the model to learn task-specific representations that directly optimize the planning objective.

In this project, we implement **CHAR** (Camera + History Autonomous tRajectory), a multi-modal end-to-end deep learning model that predicts the **future trajectory of a self-driving vehicle** over 60 time steps. The model fuses visual features, high-level driving intent, past motion history, and auxiliary perceptual signals (depth and semantic segmentation) in a unified architecture.


## 2. Project Objective

**Inputs:**
- **RGB image** (200×300): encodes the current scene context
- **Driving command** (`forward`, `left`, `right`): high-level intent from a planner
- **Past trajectory** (21 steps × 6 features): kinematic history with speed and curvature
- **Depth map** (200×300): geometric scene structure (auxiliary supervision only)
- **Semantic segmentation** (200×300, 15 classes): scene understanding (auxiliary supervision only)

**Output:**
- Future trajectory **(60 × 2)**: predicted (x, y) positions in the vehicle's local coordinate frame, relative to the last known position


## 3. Dataset

We use a curated subset of the **nuPlan dataset**, a large-scale real-world autonomous driving benchmark collected in multiple cities.

| Split      | Samples | Usage |
|------------|---------|-------|
| Training   | 5,000   | Gradient updates |
| Validation | 1,000   | Checkpoint selection (best ADE) |
| Test       | 1,000   | Kaggle leaderboard submission |


## 4. Data Preprocessing

### 4.1 Image
Images are normalized using ImageNet statistics before being fed to the EfficientNet-B0 backbone:
- `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`

### 4.2 Motion History: Rich 6-dim encoding

The raw history format `[x, y, heading]` is enriched into a **6-dimensional representation** to give the model explicit kinematic context beyond raw position:

| Feature | Formula | Why |
|---------|---------|-----|
| x, y | raw position | spatial location |
| sin(h), cos(h) | heading decomposed | avoids ±π discontinuity |
| speed | `‖Δ(x,y)‖` | magnitude of motion |
| curvature | `arctan2(sin(Δh), cos(Δh))` | turning rate, wraparound-safe |

Speed and curvature allow the model to distinguish a slow turn from a fast straight, information invisible in raw (x, y, h) alone.

### 4.3 Depth
Normalized per-sample: `depth /= depth.max()`. Used exclusively as an **auxiliary supervision signal** — the model learns to reconstruct depth from its backbone features, which forces the encoder to learn geometrically-aware representations.

### 4.4 Data Augmentation (prob=0.5)

| Augmentation | Details | Why |
|---|---|---|
| Horizontal flip | image + `x->-x`, `sin(h)->-sin(h)`, curvature flip | Doubles effective dataset |
| Command swap | `left = right` after flip | Keeps command consistent with flipped image |
| Gaussian noise | σ=0.05 on history (x, y) | Regularizes against exact history matching |
| Color jitter | brightness, contrast, saturation, hue | Visual robustness to lighting changes |


## 5. Model Architecture: CHAR
The following plots illustrate the convergence of the model.

![Pipeline_m2](assets/pipeline_m2.png)

The V2 architecture makes three key improvements over the Milestone 1 ResNet-34 baseline:
1. **EfficientNet-B0** instead of ResNet-34: richer features at similar parameter count
2. **Bidirectional GRU** instead of unidirectional: sees both past trend and recent dynamics
3. **Auxiliary perception heads**: regularize the backbone with depth and semantic tasks

### 5.1 Image Encoder (EfficientNet-B0) -> `img_feat (B, 256)`

EfficientNet-B0 was chosen over ResNet-34 for its better accuracy/efficiency tradeoff. The full feature extractor (excluding classification head) outputs a `(B, 1280, h, w)` feature map.

- **Global average pooling** -> `(B, 1280)`
- **Projection**: `Linear(1280->256) + ReLU + Dropout`

The auxiliary decoders (depth, semantic) branch directly from the 1280-channel feature map **before** pooling, giving them access to spatial structure.

### 5.2 Command Embedding -> `cmd_feat (B, 64)`

A learned `nn.Embedding(3, 64)` maps the discrete driving command to a dense 64-dimensional vector. This is concatenated into the fusion,  the model learns to condition its trajectory on the intended maneuver.

### 5.3 History Encoder -> `hist_feat (B, 512)`

**Bidirectional GRU** (2 layers, hidden=256 per direction -> 512-dim output):

The bidirectional architecture processes the 21 history steps in both forward and backward directions simultaneously. The forward pass captures the causal trend (where the vehicle has been going), while the backward pass captures the most recent state with full context. This outperforms unidirectional GRU on trajectory prediction tasks.

**Temporal Attention** then computes a weighted sum of the 21 GRU output states:
```
scores = Linear(512->1)(gru_outputs)    # (B, 21)
weights = softmax(scores)
hist_feat = weighted_sum(gru_outputs)  # (B, 512)
```
Rather than relying solely on the final GRU state (which may "forget" earlier events), attention lets the model selectively focus on the most informative historical steps, the moment a turn began, or a sudden deceleration.

### 5.4 Fusion MLP -> `hidden (B, 512)`

The three modalities are concatenated and passed through a 2-layer MLP:
```
[img_feat(256) | cmd_feat(64) | hist_feat(512)] = 832-dim
-> Linear(832->512) -> ReLU -> Dropout -> Linear(512->512) -> ReLU
```

### 5.5 Trajectory Decoder -> `trajectory (B, 60, 2)`

A non-autoregressive **MLP decoder** predicts all 60 future waypoints in a single forward pass:
```
Linear(512->512) -> ReLU -> Dropout -> Linear(512->180) -> reshape(60, 3)
```

The 180 values represent 60 deltas of (Δx, Δy, Δheading). Final trajectory:
```
traj[t] = history[-1, :2] + cumsum(deltas[:t])
```

**Why cumsum (not direct positions)?** Predicting deltas enforces temporal continuity, the trajectory cannot "jump" discontinuously. Each step builds on the previous one, anchored at the last known position (which is (0,0) after origin normalization).

**Why non-autoregressive?** Autoregressive decoders (GRU step-by-step) accumulate errors: an error at step t propagates to all subsequent steps. The MLP predicts all 60 steps simultaneously, avoiding this cascade.

### 5.6 Auxiliary Perception Heads

Both heads decode the **full 1280-channel spatial feature map** through 5 ConvTranspose2d blocks:

```
(B, 1280, h, w) -> 512 -> 256 -> 128 -> 64 -> 32 -> out_channels
-> Upsample(200, 300)
```

Each block: `ConvTranspose2d + BatchNorm2d + ReLU`.

- **Depth head**: final `Sigmoid` -> `(B, 1, 200, 300)` in [0,1]
- **Semantic head**: final `(B, 15, 200, 300)` logits

**Why auxiliary tasks help:** Reconstructing depth forces the backbone to encode geometric scene structure (distances, obstacles). Predicting semantics forces it to distinguish road from sidewalk from vehicles. These representations are also useful for trajectory prediction, acting as implicit regularizers that improve generalization on the small 5K dataset.


## 6. Training Setup

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| Optimizer | AdamW | Weight decay decoupled from gradient, better generalization |
| Learning rate | 5e-4 | Found via experimentation |
| Weight decay | 1e-4 | Light regularization |
| Scheduler | **OneCycleLR** (10% warmup) | Warm-up avoids early divergence; cosine decay converges smoothly |
| Batch size | 32 | Memory/stability tradeoff |
| Epochs | 150–300 | OneCycleLR requires specifying total steps upfront |
| Gradient clipping | norm = 1.0 | Prevents gradient explosion from aux losses |
| Seed | 42 | Reproducibility |

**Why OneCycleLR over ReduceLROnPlateau?** ReduceLROnPlateau reduces the LR every time validation stops improving. With a noisy val ADE (natural variation ±0.05), it triggers too aggressively and the LR decays to the minimum in ~100 epochs, freezing learning. OneCycleLR maintains a scheduled decay regardless of validation noise.


## 7. Loss Function

### 7.1 Trajectory: Weighted Huber Loss

```
L_traj = mean_t( huber(pred_t[x,y], target_t[x,y], δ=1.0) × w_t )
w_t = linspace(0.5, 2.5, T=60),  normalized so mean(w) = 1
```

**Why Huber instead of MSE?** Huber (smooth L1) is quadratic for small errors and linear for large ones. This makes it robust to outlier predictions, a single catastrophically wrong waypoint does not dominate the gradient.

**Why temporal weighting (near_weight=0.5, far_weight=2.5)?** Predicting the near future (next 1s) is easy, the vehicle is almost certainly continuing its current motion. The far future (5-6s ahead) is harder and more valuable. The ramp from 0.5× to 2.5× places 5× more emphasis on long-horizon accuracy, pushing the model to reason further ahead.

### 7.2 Smoothness Regularization

```
L_smooth = mean( acceleration² ) × 0.05
```
where acceleration = second difference of predicted positions.

Penalizes trajectories that change speed or direction abruptly. In real driving, such jerk is physically uncomfortable and often physically impossible. This regularizer improves trajectory quality without hurting ADE.

### 7.3 Auxiliary Losses with Ramp

```
aux_ramp = min(1.0, epoch / 10)
L_total = L_traj + 0.05·L_smooth
        + aux_ramp × 0.1  × L1(depth_pred, depth_gt)
        + aux_ramp × 0.2  × CrossEntropy(sem_pred, sem_gt)
```

**Why the ramp?** In early training, the backbone features are random. Fully weighting the auxiliary losses from epoch 1 would cause the backbone to optimize for depth/semantic reconstruction before it has learned any useful trajectory features. The 10-epoch ramp lets trajectory learning stabilize first, then auxiliary tasks kick in gradually.


## 8. Results

### 8.1 Training Progress
The following plots illustrate the convergence of the model.

![Training Loss and Validation ADE Curves](assets/val_ade_et_train_loss_M2.png)

### 8.2 Best Result

| Configuration | Val ADE | Kaggle ADE |
|---------------|---------|------------|
| ResNet-34 + MLP (Milestone 1 baseline) | 1.71 | 1.74 |
| EfficientNet-B0 + BiGRU + Aux heads (V2) | **1.609** | **1.5795** |

### 8.3 Qualitative Results: Predicted vs Ground Truth Trajectories

Each sample shows: **camera image** (top) and **top-down bird's eye view** (bottom).

<p align="center">
  <img src="assets/trajectory_predictions4.png" width="45%"/>
  <img src="assets/trajectory_predictions3.png" width="45%"/>
</p>
<p align="center">
  <img src="assets/trajectory_predictions2.png" width="45%"/>
  <img src="assets/trajectory_predictions.png" width="45%"/>
</p>

**Analysis:** Predictions on straight-line trajectories (`forward` command) are accurate with low ADE. However, curved trajectories show larger errors, the model struggles to anticipate turns. This is expected: the training set is heavily imbalanced toward `forward` driving, with no `left` and `right` samples. The model therefore learns a strong prior toward going straight, which penalizes any deviation from a linear path.


### Ablation Experiments

| Experiment | Val ADE | Why it failed / what we learned |
|-----------|---------|----------------------------------|
| CLIP ViT-B/32 encoder (frozen) | ~1.91 | Hash mismatch issues on cluster; frozen features suboptimal for this task |
| DINOv2 for depth (frozen) | ~2.09 | Combined with other changes caused overfitting; 5K samples insufficient |
| Partial unfreeze of encoders | ~2.09 | Too many parameters unlocked at once; severe overfitting |
| Transformer trajectory decoder | ~2.20 | Unstable training; 21-step history too short for attention to be effective |
| Teacher forcing (GRU decoder) | diverged | GT deltas mixed raw heading with sin-encoded history, mismatch caused instability |
| Weighted MSE max_weight=5000 | ~1.91 | Gradient spikes (batch loss reached 283); training very noisy |
| Huber + max_weight=10 | ~1.88 | More stable; Huber robustness helps |
| dropout=0.2 (more regularization) | ~1.95 | Slowed convergence; 0.1 optimal for 150 epochs |
| **V2: EfficientNet + BiGRU + Huber + OneCycleLR + Aux** | **1.609** | Best overall |


## 9. Project Structure

```
CHAR/
├── src/
│   ├── model.py          # DrivingPlanner 
│   ├── model_v2.py       # DrivingPlannerV2 -> (Milestone 2 — EfficientNet-B0, BiGRU, aux heads)
│   ├── train.py          # Training script 
│   ├── train_v2.py       # Training script -> (Milestone 2 — Huber loss, OneCycleLR, aux ramp)
│   ├── data_loader.py    # Dataset, rich history, origin normalization, augmentation
│   ├── eval.py           # Inference & CSV generation 
│   └── eval_v2.py        # Inference & CSV generation -> (Milestone 2)
├── data/                 # Dataset splits (train, val, test_public)
├── checkpoints/          # Saved model checkpoints
├── submissions/          # Generated CSV files for Kaggle
└── requirements.txt
```


## 10. How to Run

### Training

```bash
python src/train_v2.py \
  --data_dir data \
  --ckpt_dir checkpoints/v2 \
  --epochs 300 --batch_size 32 --lr 5e-4 \
  --dropout 0.1 --augment_prob 0.5 \
  --use_depth_aux --lambda_depth 0.1 \
  --use_semantic_aux --lambda_semantic 0.2 \
  --near_weight 0.5 --far_weight 2.5 \
  --seed 42
```

### Inference / Submission

```bash
python src/eval_v2.py \
  --data_dir data \
  --ckpt_dir checkpoints/v2 \
  --output_dir submissions
```


## 11. Authors

- Tomas Garate Anderegg & Jules Streit
- EPFL — Deep Learning for Autonomous Vehicles (DLAV)
