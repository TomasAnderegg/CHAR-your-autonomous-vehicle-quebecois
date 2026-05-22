"""
Step 3 — Train from scratch on train + val_real (aux losses disabled).
Validates on a held-out 10% of val_real. Generates submission_phase3_mixed.csv.

Usage:
    python src/train_m3_mixed.py \
        --train_dir data/train \
        --val_dir   data/val_real \
        --test_dir  data/test_public_real \
        --ckpt_out  checkpoints/m3_mixed/best.pth \
        --output    submissions/submission_phase3_mixed.csv \
        --epochs    100
"""
import os, sys, csv, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torchvision import transforms
from tqdm import tqdm
import wandb

sys.path.append(os.path.dirname(__file__))
from data_loader import M3Dataset
from model_v2    import DrivingPlannerV2


# ── Real-data augmentation wrapper ────────────────────────────────────────────
class RealAugDataset(torch.utils.data.Dataset):
    def __init__(self, base_ds, augment_prob=0.7):
        self.ds           = base_ds
        self.augment_prob = augment_prob
        self.color_jitter = transforms.ColorJitter(0.4, 0.4, 0.4, 0.15)
        self.blur         = transforms.GaussianBlur(5, sigma=(0.1, 2.0))
        self.grayscale    = transforms.RandomGrayscale(p=0.15)

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx):
        s = dict(self.ds[idx])
        if random.random() < self.augment_prob:
            cam = s['camera']
            if random.random() < 0.8:  cam = self.color_jitter(cam)
            if random.random() < 0.15: cam = self.grayscale(cam)
            if random.random() < 0.3:  cam = self.blur(cam)
            if random.random() < 0.3:  cam = (cam + torch.randn_like(cam)*0.04).clamp(0,1)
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
        ade    = compute_ade(pred, batch['future'].to(device))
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

    wandb.init(project="dlav-m3", entity="tjga-98-epfl",
               name=f"mixed_aug{args.augment_prob}_lr{args.lr}_ep{args.epochs}",
               config=vars(args), mode=args.wandb_mode)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ── val_real: 90% train / 10% val ────────────────────────────────────
    val_real_ds = M3Dataset(args.val_dir, test=False, is_real=True,
                            augment_prob=0.0, use_rich_history=True)
    n           = len(val_real_ds)
    indices     = list(range(n)); random.shuffle(indices)
    n_val       = max(1, int(0.1 * n))
    real_train_subset = Subset(val_real_ds, indices[n_val:])
    real_val_subset   = Subset(val_real_ds, indices[:n_val])

    # ── Simulated train data ──────────────────────────────────────────────
    sim_train_ds = M3Dataset(args.train_dir, test=False, is_real=False,
                             augment_prob=args.augment_prob, use_rich_history=True)

    # ── Real train with augmentation ──────────────────────────────────────
    real_aug_ds = RealAugDataset(real_train_subset, augment_prob=args.augment_prob)

    # ── Combined dataset ──────────────────────────────────────────────────
    combined_ds  = ConcatDataset([sim_train_ds, real_aug_ds])
    train_loader = DataLoader(combined_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers)
    val_loader   = DataLoader(real_val_subset, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers)
    print(f"Train: {len(combined_ds)} (sim={len(sim_train_ds)}, real={len(real_aug_ds)}) | Val: {len(real_val_subset)}")

    # ── Model from scratch ────────────────────────────────────────────────
    model = DrivingPlannerV2(
        history_input_dim=6,
        use_depth_aux=False,
        use_semantic_aux=False,
        decoder_type=args.decoder_type,
        dropout=args.dropout,
    ).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = OneCycleLR(optimizer, max_lr=args.lr,
                           steps_per_epoch=len(train_loader),
                           epochs=args.epochs, pct_start=0.1)

    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt_out)), exist_ok=True)
    best_ade     = float('inf')
    recent_ades  = []   # sliding window for smoothed val ADE

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            pred, _, _ = model(batch['camera'].to(device),
                               batch['driving_command'].to(device),
                               batch['history'].to(device))
            loss = torch.norm(pred[..., :2] - batch['future'].to(device)[..., :2], dim=-1).mean()
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        val_ade   = validate(model, val_loader, device)
        avg_loss  = total_loss / len(train_loader)
        lr_now    = optimizer.param_groups[0]['lr']

        # Smoothed val ADE — sliding window of last 5 epochs
        recent_ades.append(val_ade)
        if len(recent_ades) > 5:
            recent_ades.pop(0)
        smoothed_ade = sum(recent_ades) / len(recent_ades)

        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | Val ADE: {val_ade:.4f} | Smoothed: {smoothed_ade:.4f} | LR: {lr_now:.2e}")

        wandb.log({
            'epoch':        epoch,
            'train_loss':   avg_loss,
            'val_ade':      val_ade,
            'val_ade_smooth': smoothed_ade,
            'best_val_ade': min(best_ade, smoothed_ade),
            'lr':           lr_now,
        })

        # Save based on smoothed ADE (needs at least 3 epochs in window)
        if len(recent_ades) >= 3 and smoothed_ade < best_ade:
            best_ade = smoothed_ade
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'val_ade': val_ade, 'smoothed_ade': smoothed_ade,
                        'args': vars(args)}, args.ckpt_out)
            print(f"  ✓ Saved best (smoothed ADE={best_ade:.4f}, raw={val_ade:.4f})")
            wandb.run.summary['best_val_ade']    = best_ade
            wandb.run.summary['best_epoch']      = epoch

    print(f"\nBest val ADE: {best_ade:.4f}")
    wandb.finish()
    ckpt = torch.load(args.ckpt_out, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    run_inference(model, args.test_dir, args.output, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir',    type=str, default='/home/garate/CHAR/data/train')
    parser.add_argument('--val_dir',      type=str, default='/home/garate/CHAR/data/val_real')
    parser.add_argument('--test_dir',     type=str, default='/home/garate/CHAR/data/test_public_real')
    parser.add_argument('--ckpt_out',     type=str, default='/home/garate/CHAR/checkpoints/m3_mixed/best.pth')
    parser.add_argument('--output',       type=str, default='/home/garate/CHAR/submissions/submission_phase3_mixed.csv')
    parser.add_argument('--epochs',       type=int,   default=100)
    parser.add_argument('--batch_size',   type=int,   default=32)
    parser.add_argument('--lr',           type=float, default=5e-4)
    parser.add_argument('--num_workers',  type=int,   default=2)
    parser.add_argument('--augment_prob', type=float, default=0.7)
    parser.add_argument('--decoder_type', type=str,   default='mlp')
    parser.add_argument('--dropout',      type=float, default=0.1)
    parser.add_argument('--wandb_mode',   type=str,   default='online',
                        choices=['online', 'offline', 'disabled'])
    main(parser.parse_args())

# runai submit m3-mixed   --image registry.rcp.epfl.ch/ee-559-garate/my-toolbox:v0.2   --gpu 1 --pvc home:${HOME} -e HOME=${HOME}   -e WANDB_API_KEY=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   --run-as-uid 214984 --run-as-gid 30264 --large-shm   --command -- python3 /home/garate/CHAR/src/train_m3_mixed.py     --train_dir /home/garate/CHAR/data/train     --val_dir   /home/garate/CHAR/data/val_real     --test_dir  /home/garate/CHAR/data/test_public_real     --ckpt_out  /home/garate/CHAR/checkpoints/m3_mixed/best.pth     --output    /home/garate/CHAR/submissions/submission_phase3_mixed.csv     --epochs 100 --lr 5e-4 --batch_size 32 --num_workers 2