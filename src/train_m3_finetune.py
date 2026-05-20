"""
Step 2 — Fine-tune M2 on val_real (90/10 split), then infer on test_public_real.
LR=1e-5, no aux losses, real-data augmentation.

Usage:
    python src/train_m3_finetune.py \
        --ckpt      checkpoints/v2/best_v2.pth \
        --val_dir   data/val_real \
        --test_dir  data/test_public_real \
        --ckpt_out  checkpoints/m3_finetune/best.pth \
        --output    submissions/submission_phase3_finetune.csv \
        --epochs    30
"""
import os, sys, csv, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torchvision import transforms
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))
from data_loader import M3Dataset
from model_v2    import DrivingPlannerV2


# ── Augmentation for real data ────────────────────────────────────────────────
class RealAugDataset(torch.utils.data.Dataset):
    """Wraps M3Dataset (real) and applies sim-to-real augmentation."""
    def __init__(self, base_ds, augment_prob=0.7):
        self.ds           = base_ds
        self.augment_prob = augment_prob
        self.color_jitter = transforms.ColorJitter(0.4, 0.4, 0.4, 0.15)
        self.blur         = transforms.GaussianBlur(5, sigma=(0.1, 2.0))
        self.grayscale    = transforms.RandomGrayscale(p=0.15)

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx):
        s = dict(self.ds[idx])   # copy so we don't mutate cache
        if random.random() < self.augment_prob:
            cam = s['camera']
            if random.random() < 0.8:  cam = self.color_jitter(cam)
            if random.random() < 0.15: cam = self.grayscale(cam)
            if random.random() < 0.3:  cam = self.blur(cam)
            if random.random() < 0.3:  cam = (cam + torch.randn_like(cam)*0.04).clamp(0,1)
            # Horizontal flip + command swap
            cam = torch.flip(cam, dims=[2])
            s['history'][:, 0] = -s['history'][:, 0]
            s['history'][:, 2] = -s['history'][:, 2]
            s['history'][:, 5] = -s['history'][:, 5]
            if 'future' in s:
                s['future'][:, 0] = -s['future'][:, 0]
                s['future'][:, 2] = -s['future'][:, 2]
            cmd = s['driving_command'].item()
            if cmd == 1: cmd = 2
            elif cmd == 2: cmd = 1
            s['driving_command'] = torch.tensor(cmd, dtype=torch.long)
            s['camera'] = cam
        return s


def load_m2(ckpt_path, device, dropout=0.1):
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = DrivingPlannerV2(history_input_dim=6, use_depth_aux=False,
                              use_semantic_aux=False, decoder_type='mlp',
                              dropout=dropout).to(device)
    m, u = model.load_state_dict(ckpt['model_state'], strict=False)
    print(f"Loaded M2 | missing={len(m)} | unexpected={len(u)}")
    return model


def compute_ade(pred, target):
    return torch.norm(pred[..., :2] - target[..., :2], dim=-1).mean(dim=1).mean()


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        pred, _, _ = model(batch['camera'].to(device),
                           batch['driving_command'].to(device),
                           batch['history'].to(device))
        ade = compute_ade(pred, batch['future'].to(device))
        total += ade.item() * batch['camera'].size(0)
        n     += batch['camera'].size(0)
    return total / n


def run_inference(model, test_dir, output, device):
    test_ds = M3Dataset(test_dir, test=True, is_real=True,
                        augment_prob=0.0, use_rich_history=True)
    loader  = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    preds   = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            traj, _, _ = model(batch['camera'].to(device),
                               batch['driving_command'].to(device),
                               batch['history'].to(device))
            preds.append(traj.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id'] + [f'{c}_{t}' for t in range(1,61) for c in ['x','y']])
        for i, tr in enumerate(preds):
            w.writerow([i] + [v for t in range(60) for v in [tr[t,0], tr[t,1]]])
    print(f"Submission saved -> {output}")


def main(args):
    random.seed(42); torch.manual_seed(42); np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 90/10 split of val_real
    base_ds  = M3Dataset(args.val_dir, test=False, is_real=True,
                         augment_prob=0.0, use_rich_history=True)
    n        = len(base_ds)
    indices  = list(range(n))
    random.shuffle(indices)
    n_train  = int(0.9 * n)
    train_subset = Subset(base_ds, indices[:n_train])
    val_subset   = Subset(base_ds, indices[n_train:])

    train_aug_ds = RealAugDataset(train_subset, augment_prob=args.augment_prob)
    train_loader = DataLoader(train_aug_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers)
    val_loader   = DataLoader(val_subset,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers)
    print(f"Fine-tune train: {len(train_aug_ds)} | val: {len(val_subset)}")

    model     = load_m2(args.ckpt, device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = OneCycleLR(optimizer, max_lr=args.lr,
                           steps_per_epoch=len(train_loader),
                           epochs=args.epochs, pct_start=0.1)

    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt_out)), exist_ok=True)
    best_ade = float('inf')

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            pred, _, _ = model(batch['camera'].to(device),
                               batch['driving_command'].to(device),
                               batch['history'].to(device))
            loss = torch.norm(pred[..., :2] - batch['future'].to(device)[..., :2], dim=-1).mean()
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            total_loss += loss.item()

        val_ade = validate(model, val_loader, device)
        print(f"Epoch {epoch:3d} | Loss: {total_loss/len(train_loader):.4f} | Val ADE: {val_ade:.4f}")

        if val_ade < best_ade:
            best_ade = val_ade
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'val_ade': val_ade}, args.ckpt_out)
            print(f"  ✓ Saved best (ADE={best_ade:.4f})")

    print(f"\nBest val ADE: {best_ade:.4f}")
    ckpt = torch.load(args.ckpt_out, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    run_inference(model, args.test_dir, args.output, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt',         type=str, default='/home/garate/CHAR/checkpoints/v2/best_v2.pth')
    parser.add_argument('--val_dir',      type=str, default='/home/garate/CHAR/data/val_real')
    parser.add_argument('--test_dir',     type=str, default='/home/garate/CHAR/data/test_public_real')
    parser.add_argument('--ckpt_out',     type=str, default='/home/garate/CHAR/checkpoints/m3_finetune/best.pth')
    parser.add_argument('--output',       type=str, default='/home/garate/CHAR/submissions/submission_phase3_finetune.csv')
    parser.add_argument('--epochs',       type=int,   default=30)
    parser.add_argument('--batch_size',   type=int,   default=16)
    parser.add_argument('--lr',           type=float, default=1e-5)
    parser.add_argument('--num_workers',  type=int,   default=2)
    parser.add_argument('--augment_prob', type=float, default=0.7)
    main(parser.parse_args())
