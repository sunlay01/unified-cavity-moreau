#!/bin/bash
#SBATCH -p GPU
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -J singleLOO
#SBATCH -o singleloo-%j.log
source env.sh
"$PY" -u loo/single.py cm-rho95 single
