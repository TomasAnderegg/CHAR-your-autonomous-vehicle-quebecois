"""
Visualise predicted vs GT trajectories + camera image for N val samples.
Saves to assets/trajectory_predictions.png

Usage:
    python assets/visualize_trajectories.py \
        --ckpt_dir checkpoints/v2 \
        --ckpt_name best_v2.pth \
        --data_dir data \
        --n_samples 6 \
        --output assets/trajectory_predictions.png
"""

import os
import sys
import argparse
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torchvision import transforms

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from data_loader import AugmentedNuPlanDataset, get_data_paths
from model_v2 import DrivingPlannerV2

COMMAND_NAMES = {0: 'Forward', 1: 'Left', 2: 'Right'}

INVERSE_NORMALIZE = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)


def load_model(ckpt_dir, ckpt_name, device):
    ckpt  = torch.load(os.path.join(ckpt_dir, ckpt_name), map_location=device)
    saved = ckpt.get('args', {})
    model = DrivingPlannerV2(
        history_input_dim=6,
        use_depth_aux=saved.get('use_depth_aux', False),
        use_semantic_aux=saved.get('use_semantic_aux', False),
        decoder_type=saved.get('decoder_type', 'mlp'),
        dropout=saved.get('dropout', 0.1),
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"Loaded checkpoint (epoch {ckpt['epoch']}, val ADE={ckpt['val_ade']:.4f})")
    return model


def get_diverse_indices(dataset, n=6, min_displacement=3.0):
    """Pick samples covering forward, left, right — skip quasi-stationary vehicles."""
    by_cmd = {0: [], 1: [], 2: []}
    for i in range(len(dataset)):
        s = dataset[i]
        # Filter: total future displacement must be > min_displacement metres
        future = s['future'][:, :2]
        total_disp = torch.norm(future[-1] - future[0]).item()
        if total_disp < min_displacement:
            continue
        c = s['driving_command'].item()
        by_cmd[c].append(i)

    indices = []
    per_cmd = max(1, n // 3)
    for cmd_indices in by_cmd.values():
        if cmd_indices:
            indices.extend(random.sample(cmd_indices, min(per_cmd, len(cmd_indices))))
    random.shuffle(indices)
    return indices[:n]


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = load_model(args.ckpt_dir, args.ckpt_name, device)

    paths  = get_data_paths(args.data_dir)
    val_ds = AugmentedNuPlanDataset(
        paths['val'], test=False,
        augment_prob=0.0, use_rich_history=True,
    )

    indices = get_diverse_indices(val_ds, n=args.n_samples)
    print(f"Selected samples: {indices}")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    saved_paths = []

    for i, idx in enumerate(indices):
        data    = val_ds[idx]
        image   = data['camera'].unsqueeze(0).to(device)
        command = data['driving_command'].unsqueeze(0).to(device)
        history = data['history'].unsqueeze(0).to(device)
        future  = data['future']
        cmd     = data['driving_command'].item()

        with torch.no_grad():
            traj, _, _ = model(image, command, history)
        pred = traj[0].cpu()

        ade = torch.norm(pred[:, :2] - future[:, :2], dim=-1).mean().item()

        fig, (ax_cam, ax_traj) = plt.subplots(2, 1, figsize=(4, 7))

        # ── Camera ───────────────────────────────────────────────────
        camera_img = INVERSE_NORMALIZE(data['camera']).clamp(0, 1).permute(1, 2, 0)
        ax_cam.imshow(camera_img.numpy())
        ax_cam.set_title(f"{COMMAND_NAMES[cmd]}  |  ADE = {ade:.2f} m",
                         fontsize=11, fontweight='bold')
        ax_cam.axis('off')

        # ── Top-down trajectory ───────────────────────────────────────
        hist_xy = data['history'][:, :2].numpy()
        gt_xy   = future[:, :2].numpy()
        pred_xy = pred[:, :2].numpy()

        ax_traj.plot(hist_xy[:, 0], hist_xy[:, 1], 'o-',
                     color='gold', linewidth=2, markersize=3, label='History', zorder=3)
        ax_traj.plot(hist_xy[-1, 0], hist_xy[-1, 1], 'o',
                     color='gold', markersize=7, zorder=4)
        ax_traj.plot(gt_xy[:, 0], gt_xy[:, 1], 'o-',
                     color='limegreen', linewidth=2, markersize=2, label='GT', zorder=2)
        ax_traj.plot(pred_xy[:, 0], pred_xy[:, 1], '--',
                     color='tomato', linewidth=2, label='Prediction', zorder=2)
        for t in range(0, len(gt_xy), 5):
            ax_traj.plot([gt_xy[t, 0], pred_xy[t, 0]],
                         [gt_xy[t, 1], pred_xy[t, 1]],
                         color='gray', alpha=0.3, linewidth=0.8, zorder=1)

        cx = np.concatenate([hist_xy[:, 0], gt_xy[:, 0], pred_xy[:, 0]])
        cy = np.concatenate([hist_xy[:, 1], gt_xy[:, 1], pred_xy[:, 1]])
        margin = max(5.0, (cx.max()-cx.min())*0.15, (cy.max()-cy.min())*0.15)
        ax_traj.set_xlim(cx.min()-margin, cx.max()+margin)
        ax_traj.set_ylim(cy.min()-margin, cy.max()+margin)
        ax_traj.legend(loc='upper right', fontsize=8)
        ax_traj.set_aspect('equal')
        ax_traj.grid(True, linestyle='--', alpha=0.7)
        ax_traj.set_xlabel('x (m)', fontsize=9)
        ax_traj.set_ylabel('y (m)', fontsize=9)
        ax_traj.tick_params(labelsize=8)

        fig.tight_layout()
        sample_path = os.path.join(out_dir, f'traj_sample_{i}.png')
        fig.savefig(sample_path, dpi=130, bbox_inches='tight')
        plt.close(fig)
        saved_paths.append(sample_path)
        print(f"  Saved sample {i} → {sample_path}")

    print(f"\nAll {len(saved_paths)} individual images saved.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir',  type=str, default='/home/garate/CHAR/checkpoints/v2')
    parser.add_argument('--ckpt_name', type=str, default='best_v2.pth')
    parser.add_argument('--data_dir',  type=str, default='/home/garate/CHAR/data')
    parser.add_argument('--n_samples', type=int, default=6)
    parser.add_argument('--output',    type=str,
                        default='/home/garate/CHAR/assets/trajectory_predictions.png')
    parser.add_argument('--seed',      type=int, default=42)
    args = parser.parse_args()
    main(args)
