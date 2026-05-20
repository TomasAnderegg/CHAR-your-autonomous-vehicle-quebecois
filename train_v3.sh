#!/bin/bash
#SBATCH --job-name=dlav-m3
#SBATCH --output=logs/train_v3_%j.log
#SBATCH --error=logs/train_v3_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00

set -e
module load gcc python cuda
export PATH="/home/jrsimon/miniconda3/envs/dlav_env/bin:$PATH"
cd /home/jrsimon/final-project-char

mkdir -p logs checkpoints/v3 /home/jrsimon/DLAV_results

/home/jrsimon/miniconda3/envs/dlav_env/bin/python src/train_v3.py \
    --train_dir    data/train/train \
    --val_real_dir data/val_real/val_real \
    --ckpt_dir     checkpoints/v3 \
    --ckpt_name    best_v3.pth \
    --pretrained   best_v2/best_v2.pth \
    --epochs       50 \
    --batch_size   32 \
    --lr           1e-4 \
    --num_workers  4 \
    --augment_prob 0.7 \
    --dropout      0.1 \
    --decoder_type mlp \
    --wandb_mode   disabled

cp checkpoints/v3/best_v3.pth /home/jrsimon/DLAV_results/best_v3.pth
echo "Best checkpoint exported to /home/jrsimon/DLAV_results/best_v3.pth"
