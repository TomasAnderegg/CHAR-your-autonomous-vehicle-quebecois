#!/bin/bash
#SBATCH --job-name=dlav-m3
#SBATCH --output=logs/train_v3_%j.log
#SBATCH --error=logs/train_v3_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00

set -e
cd /home/garate/CHAR
mkdir -p logs checkpoints/v3 submissions

python3 src/train_v3.py \
    --train_dir    /home/garate/CHAR/data/train \
    --val_real_dir /home/garate/CHAR/data/val_real \
    --ckpt_dir     /home/garate/CHAR/checkpoints/v3 \
    --ckpt_name    best_v3.pth \
    --pretrained   /home/garate/CHAR/checkpoints/v2/best_v2.pth \
    --epochs       50 \
    --batch_size   32 \
    --lr           1e-4 \
    --num_workers  2 \
    --augment_prob 0.7 \
    --dropout      0.1 \
    --decoder_type mlp \
    --seed         42 \
    --wandb_mode   online

echo "Done. Best checkpoint at /home/garate/CHAR/checkpoints/v3/best_v3.pth"
