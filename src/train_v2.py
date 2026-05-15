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
from data_loader import AugmentedNuPlanDataset, get_data_paths
from model_v2 import DrivingPlannerV2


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
        pred, _, _ = model(image, command, history)
        ade = compute_ade(pred, future)
        total_ade += ade.item() * image.size(0)
        n += image.size(0)
    return total_ade / n


def train(args):
    set_seed(args.seed)

    wandb.init(project="dlav-m2", entity="tjga-98-epfl",
               config=vars(args), mode=args.wandb_mode)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | Seed: {args.seed}")

    paths    = get_data_paths(args.data_dir)
    train_ds = AugmentedNuPlanDataset(paths['train'], test=False,
                                      augment_prob=args.augment_prob,
                                      use_rich_history=True)
    val_ds   = AugmentedNuPlanDataset(paths['val'],   test=False,
                                      augment_prob=0.0,
                                      use_rich_history=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(args.num_workers > 0))
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=(args.num_workers > 0))
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    model = DrivingPlannerV2(
        history_input_dim=6,
        use_depth_aux=args.use_depth_aux,
        use_semantic_aux=args.use_semantic_aux,
        decoder_type=args.decoder_type,
        dropout=args.dropout,
    ).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = OneCycleLR(optimizer, max_lr=args.lr,
                           steps_per_epoch=len(train_loader),
                           epochs=args.epochs, pct_start=0.1)

    best_val_ade = float('inf')
    start_epoch  = 1
    os.makedirs(args.ckpt_dir, exist_ok=True)

    if args.resume:
        ckpt = torch.load(os.path.join(args.ckpt_dir, args.ckpt_name), map_location=device)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        best_val_ade = ckpt['val_ade']
        start_epoch  = ckpt['epoch'] + 1
        print(f"Resumed from epoch {ckpt['epoch']} | Best ADE: {best_val_ade:.4f}")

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
            pred, depth_pred, semantic_pred = model(image, command, history)

            aux_ramp = min(1.0, epoch / 10)
            loss = weighted_huber_loss(pred, future, args.near_weight, args.far_weight)
            loss = loss + 0.05 * smoothness_loss(pred)

            if args.use_depth_aux and depth_pred is not None:
                loss = loss + aux_ramp * args.lambda_depth * F.l1_loss(depth_pred, batch['depth'].to(device))

            if args.use_semantic_aux and semantic_pred is not None:
                loss = loss + aux_ramp * args.lambda_semantic * F.cross_entropy(semantic_pred, batch['semantic'].to(device))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss /= len(train_loader)
        val_ade = validate(model, val_loader, device)
        lr_now  = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch:3d} | Loss: {train_loss:.4f} | Val ADE: {val_ade:.4f} | LR: {lr_now:.2e}")
        wandb.log({'train_loss': train_loss, 'val_ade': val_ade, 'lr': lr_now, 'epoch': epoch})

        if val_ade < best_val_ade:
            best_val_ade = val_ade
            tmp = os.path.join(args.ckpt_dir, args.ckpt_name) + '.tmp'
            try:
                torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                            'optimizer_state': optimizer.state_dict(),
                            'val_ade': val_ade, 'args': vars(args)}, tmp)
                os.replace(tmp, os.path.join(args.ckpt_dir, args.ckpt_name))
                print(f"  ✓ Saved best (ADE={best_val_ade:.4f})")
            except Exception as e:
                print(f"  ✗ Save failed: {e}")

    print(f"\nBest Val ADE: {best_val_ade:.4f}")
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',         type=str,   default='/home/garate/CHAR/data')
    parser.add_argument('--ckpt_dir',         type=str,   default='/home/garate/CHAR/checkpoints')
    parser.add_argument('--ckpt_name',        type=str,   default='best_v2.pth')
    parser.add_argument('--epochs',           type=int,   default=150)
    parser.add_argument('--batch_size',       type=int,   default=32)
    parser.add_argument('--lr',               type=float, default=5e-4)
    parser.add_argument('--num_workers',      type=int,   default=2)
    parser.add_argument('--augment_prob',     type=float, default=0.5)
    parser.add_argument('--dropout',          type=float, default=0.1)
    parser.add_argument('--decoder_type',     type=str,   default='mlp', choices=['mlp', 'gru'])
    parser.add_argument('--use_depth_aux',    action='store_true')
    parser.add_argument('--lambda_depth',     type=float, default=0.1)
    parser.add_argument('--use_semantic_aux', action='store_true')
    parser.add_argument('--lambda_semantic',  type=float, default=0.2)
    parser.add_argument('--near_weight',      type=float, default=0.5)
    parser.add_argument('--far_weight',       type=float, default=2.5)
    parser.add_argument('--seed',             type=int,   default=42)
    parser.add_argument('--resume',           action='store_true')
    parser.add_argument('--wandb_mode',       type=str,   default='online',
                        choices=['online', 'offline', 'disabled'])
    args = parser.parse_args()
    train(args)
