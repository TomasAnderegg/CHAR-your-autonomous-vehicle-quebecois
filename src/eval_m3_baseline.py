"""
Step 1 — Baseline eval: load M2 checkpoint, run inference on test_public_real.
No training. Generates submission_phase3_baseline.csv.

Usage:
    python src/eval_m3_baseline.py \
        --ckpt   checkpoints/v2/best_v2.pth \
        --test_dir data/test_public_real \
        --output   submissions/submission_phase3_baseline.csv
"""
import os, sys, csv, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))
from data_loader import M3Dataset
from model_v2    import DrivingPlannerV2


def load_m2(ckpt_path, device):
    ckpt  = torch.load(ckpt_path, map_location=device)
    saved = ckpt.get('args', {})
    model = DrivingPlannerV2(
        history_input_dim=6,
        use_depth_aux=False,
        use_semantic_aux=False,
        decoder_type=saved.get('decoder_type', 'mlp'),
        dropout=saved.get('dropout', 0.1),
    ).to(device)
    missing, unexpected = model.load_state_dict(ckpt['model_state'], strict=False)
    print(f"Loaded M2 weights | missing={len(missing)} (aux heads) | unexpected={len(unexpected)}")
    print(f"M2 val ADE was: {ckpt.get('val_ade', 'N/A')}")
    model.eval()
    return model


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = load_m2(args.ckpt, device)

    test_ds = M3Dataset(args.test_dir, test=True, is_real=True,
                        augment_prob=0.0, use_rich_history=True)
    loader  = DataLoader(test_ds, batch_size=32, shuffle=False,
                         num_workers=0, pin_memory=True)
    print(f"Test samples: {len(test_ds)}")

    all_preds = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            image   = batch['camera'].to(device)
            command = batch['driving_command'].to(device)
            history = batch['history'].to(device)
            traj, _, _ = model(image, command, history)
            all_preds.append(traj.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    print(f"Predictions shape: {all_preds.shape}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id'] + [f'{c}_{t}' for t in range(1, 61) for c in ['x', 'y']])
        for i, traj in enumerate(all_preds):
            writer.writerow([i] + [v for t in range(60) for v in [traj[t, 0], traj[t, 1]]])
    print(f"Saved -> {args.output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt',     type=str, default='/home/garate/CHAR/checkpoints/v2/best_v2.pth')
    parser.add_argument('--test_dir', type=str, default='/home/garate/CHAR/data/test_public_real')
    parser.add_argument('--output',   type=str, default='/home/garate/CHAR/submissions/submission_phase3_baseline.csv')
    main(parser.parse_args())
