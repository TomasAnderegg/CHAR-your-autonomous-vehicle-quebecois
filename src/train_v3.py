import os
import sys
import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm
import wandb


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


sys.path.append(os.path.dirname(__file__))
from data_loader import M3Dataset
from model_v3 import DrivingPlannerV3


def weighted_huber_loss(pred, target, near_weight=0.5, far_weight=2.5):
    B, T, _ = pred.shape
    w = torch.linspace(near_weight, far_weight, T, device=pred.device)
    w = w / w.mean()
    diff = F.huber_loss(pred[..., :2], target[..., :2], delta=1.0, reduction='none')
    return (diff.mean(-1) * w.unsqueeze(0)).mean()


def smoothness_loss(pred):
    vel = pred[:, 1:, :2] - pred[:, :-1, :2]
    acc = vel[:, 1:] - vel[:, :-1]
    return (acc ** 2).mean()


def compute_ade(pred, target):
    return torch.norm(pred[..., :2] - target[..., :2], dim=-1).mean(dim=1).mean()


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_ade, n = 0.0, 0
    for batch in loader:
        image   = batch['camera'].to(device)
        command = batch['driving_command'].to(device)
        history = batch['history'].to(device)
        future  = batch['future'].to(device)
        pred = model(image, command, history)
        ade  = compute_ade(pred, future)
        total_ade += ade.item() * image.size(0)
        n += image.size(0)
    return total_ade / n


def load_v2_weights(model, ckpt_path, device):
    """Load V2 checkpoint into V3 model with strict=False (skips missing aux decoder keys)."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get('model_state', ckpt.get('model_state_dict', ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  Loaded V2 weights | missing: {len(missing)} | unexpected: {len(unexpected)}")
    if missing:
        print(f"  Missing keys (expected — aux decoders removed): {missing[:5]} ...")
    return ckpt


def train(args):
    set_seed(args.seed)

    wandb.init(project="dlav-m3", entity="tjga-98-epfl",
               config=vars(args), mode=args.wandb_mode)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | Seed: {args.seed}")

    # ── Datasets ──────────────────────────────────────────────────────────
    train_ds = M3Dataset(
        args.train_dir,
        test=False,
        is_real=False,
        augment_prob=args.augment_prob,
        use_rich_history=True,
    )
    val_ds = M3Dataset(
        args.val_real_dir,
        test=False,
        is_real=True,
        augment_prob=0.0,
        use_rich_history=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers,
                              pin_memory=(args.num_workers > 0))
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers,
                              pin_memory=(args.num_workers > 0))
    print(f"Train (sim): {len(train_ds)} | Val (real): {len(val_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────
    model = DrivingPlannerV3(
        num_commands=3,
        history_input_dim=6,
        decoder_type=args.decoder_type,
        dropout=args.dropout,
    ).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    # ── Load V2 pretrained weights ────────────────────────────────────────
    start_epoch  = 1
    best_val_ade = float('inf')

    if args.pretrained:
        print(f"Loading V2 weights from {args.pretrained} ...")
        ckpt = load_v2_weights(model, args.pretrained, device)
        print(f"  V2 best val ADE was: {ckpt.get('val_ade', 'N/A')}")

    # ── Optimizer & scheduler ─────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = OneCycleLR(
        optimizer, max_lr=args.lr,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs, pct_start=0.1,
    )

    # ── Resume from V3 checkpoint (if continuing) ─────────────────────────
    if args.resume:
        ckpt = torch.load(os.path.join(args.ckpt_dir, args.ckpt_name),
                          map_location=device)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        best_val_ade = ckpt['val_ade']
        start_epoch  = ckpt['epoch'] + 1
        print(f"Resumed from epoch {ckpt['epoch']} | Best ADE: {best_val_ade:.4f}")

    os.makedirs(args.ckpt_dir, exist_ok=True)

    # ── Training loop ─────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            image   = batch['camera'].to(device)
            command = batch['driving_command'].to(device)
            history = batch['history'].to(device)
            future  = batch['future'].to(device)

            optimizer.zero_grad()
            pred = model(image, command, history)

            loss = weighted_huber_loss(pred, future, args.near_weight, args.far_weight)
            loss = loss + 0.05 * smoothness_loss(pred)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss /= len(train_loader)
        val_ade = validate(model, val_loader, device)
        lr_now  = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch:3d} | Loss: {train_loss:.4f} | Val ADE (real): {val_ade:.4f} | LR: {lr_now:.2e}")
        wandb.log({'train_loss': train_loss, 'val_ade_real': val_ade,
                   'lr': lr_now, 'epoch': epoch})

        if val_ade < best_val_ade:
            best_val_ade = val_ade
            tmp = os.path.join(args.ckpt_dir, args.ckpt_name) + '.tmp'
            try:
                torch.save({
                    'epoch':          epoch,
                    'model_state':    model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'val_ade':        val_ade,
                    'args':           vars(args),
                }, tmp)
                os.replace(tmp, os.path.join(args.ckpt_dir, args.ckpt_name))
                print(f"  ✓ Saved best (ADE={best_val_ade:.4f})")
            except Exception as e:
                print(f"  ✗ Save failed: {e}")

    print(f"\nBest Val ADE (real): {best_val_ade:.4f}")
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir',    type=str,   default='../train/train')
    parser.add_argument('--val_real_dir', type=str,   default='../val_real/val_real')
    parser.add_argument('--ckpt_dir',     type=str,   default='../checkpoints/v3')
    parser.add_argument('--ckpt_name',    type=str,   default='best_v3.pth')
    parser.add_argument('--pretrained',   type=str,   default='../best_v2/best_v2.pth',
                        help='Path to V2 checkpoint for fine-tuning (empty = train from scratch)')
    parser.add_argument('--epochs',       type=int,   default=50)
    parser.add_argument('--batch_size',   type=int,   default=32)
    parser.add_argument('--lr',           type=float, default=1e-4)
    parser.add_argument('--num_workers',  type=int,   default=2)
    parser.add_argument('--augment_prob', type=float, default=0.7)
    parser.add_argument('--dropout',      type=float, default=0.1)
    parser.add_argument('--decoder_type', type=str,   default='mlp', choices=['mlp', 'gru'])
    parser.add_argument('--near_weight',  type=float, default=0.5)
    parser.add_argument('--far_weight',   type=float, default=2.5)
    parser.add_argument('--seed',         type=int,   default=42)
    parser.add_argument('--resume',       action='store_true',
                        help='Resume from an existing V3 checkpoint (ignores --pretrained)')
    parser.add_argument('--wandb_mode',   type=str,   default='online',
                        choices=['online', 'offline', 'disabled'])
    args = parser.parse_args()
    train(args)
