#!/bin/bash
#SBATCH -p GPU
#SBATCH --gres=gpu:4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH -J stMatrix
#SBATCH -o cell-%A_%a.log
source env.sh
cells=(cm-rho95 50n-rho95 50c-rho95 18n-rho95 18c-rho95 cm-rho99 50n-rho99 50c-rho99 18n-rho99 18c-rho99 cm-rho995 50n-rho995 50c-rho995 18n-rho995 18c-rho995 cm-OmitSubpop)
cell=${cells[$SLURM_ARRAY_TASK_ID]}
mkdir "$cell"
for rep in shared 1 2; do
 echo "$cell $rep $(date -Is)"
 "$PY" -u matrix.py "$cell" "$rep"
done
"$PY" verify_matrix.py "$cell"
echo DONE "$(date -Is)"
