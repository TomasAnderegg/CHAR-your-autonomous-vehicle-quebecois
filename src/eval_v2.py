import os
import sys
import csv
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))
from data_loader import AugmentedNuPlanDataset, get_data_paths
from model_v2 import DrivingPlannerV2


def generate_submission(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt  = torch.load(os.path.join(args.ckpt_dir, args.ckpt_name), map_location=device)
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

    paths   = get_data_paths(args.data_dir)
    test_ds = AugmentedNuPlanDataset(paths['test'], test=True,
                                     augment_prob=0.0, use_rich_history=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False,
                             num_workers=0, pin_memory=True)
    print(f"Test samples: {len(test_ds)}")

    all_preds = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            image   = batch['camera'].to(device)
            command = batch['driving_command'].to(device)
            history = batch['history'].to(device)
            traj, _, _ = model(image, command, history)
            all_preds.append(traj.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    print(f"Predictions shape: {all_preds.shape}")

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, 'submission.csv')
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['id'] + [f'{c}_{t}' for t in range(1, 61) for c in ['x', 'y']]
        writer.writerow(header)
        for i, traj in enumerate(all_preds):
            row = [i] + [val for t in range(60) for val in [traj[t, 0], traj[t, 1]]]
            writer.writerow(row)
    print(f"Submission saved → {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',   type=str, default='/home/garate/CHAR/data')
    parser.add_argument('--ckpt_dir',   type=str, default='/home/garate/CHAR/checkpoints/v2')
    parser.add_argument('--ckpt_name',  type=str, default='best_v2.pth')
    parser.add_argument('--output_dir', type=str, default='/home/garate/CHAR/submissions')
    args = parser.parse_args()
    generate_submission(args)
