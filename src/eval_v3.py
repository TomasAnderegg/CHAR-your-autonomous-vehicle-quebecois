import os
import sys
import csv
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))
from data_loader import M3Dataset
from model_v3 import DrivingPlannerV3


def generate_submission(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt  = torch.load(os.path.join(args.ckpt_dir, args.ckpt_name),
                       map_location=device)
    saved = ckpt.get('args', {})

    model = DrivingPlannerV3(
        num_commands=3,
        history_input_dim=6,
        decoder_type=saved.get('decoder_type', 'mlp'),
        dropout=saved.get('dropout', 0.1),
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"Loaded V3 checkpoint (epoch {ckpt['epoch']}, val ADE real={ckpt['val_ade']:.4f})")

    # test_public_real: no driving_command, no future — handled by M3Dataset
    test_ds = M3Dataset(
        args.test_dir,
        test=True,
        is_real=True,
        augment_prob=0.0,
        use_rich_history=True,
    )
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False,
                             num_workers=0, pin_memory=False)
    print(f"Test samples: {len(test_ds)}")

    all_preds = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            image   = batch['camera'].to(device)
            command = batch['driving_command'].to(device)
            history = batch['history'].to(device)
            traj = model(image, command, history)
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
    parser.add_argument('--test_dir',   type=str, default='../test_public_real/test_public_real')
    parser.add_argument('--ckpt_dir',   type=str, default='../checkpoints/v3')
    parser.add_argument('--ckpt_name',  type=str, default='best_v3.pth')
    parser.add_argument('--output_dir', type=str, default='../submissions')
    args = parser.parse_args()
    generate_submission(args)
