set -euo pipefail
D=$PWD
sha256sum -c source.sha
(cd "${CAVITY_DATA_ROOT:-$HOME/unified_cavity_moreau}" && sha256sum -c "$D/data.sha")
export PYTHONPATH=$D/source
export PYTHONHASHSEED=21 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${PY:-$HOME/miniconda3/envs/icl_ood_c12/bin/python}
hostname
date -Is
nvidia-smi --query-gpu=name,driver_version,uuid --format=csv
