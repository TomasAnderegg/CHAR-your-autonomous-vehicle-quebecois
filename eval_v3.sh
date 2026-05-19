#!/bin/bash
#SBATCH --job-name=dlav-eval-v3
#SBATCH --output=logs/eval_v3_%j.log
#SBATCH --error=logs/eval_v3_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

set -e
module load gcc python cuda
export PATH="/home/jrsimon/miniconda3/envs/dlav_env/bin:$PATH"
cd /home/jrsimon/final-project-char

mkdir -p logs /home/jrsimon/DLAV_results

/home/jrsimon/miniconda3/envs/dlav_env/bin/python src/eval_v3.py \
    --test_dir   test_public_real/test_public_real \
    --ckpt_dir   checkpoints/v3 \
    --ckpt_name  best_v3.pth \
    --output_dir /home/jrsimon/DLAV_results
