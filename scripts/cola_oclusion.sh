#!/usr/bin/env bash
# Ejecutar en un checkout limpio; la cola se puede retomar después del reinicio.
# Cola del estudio de oclusión (docs/occlusion.md) en lab-s004: pilot = 1 época por variante (proyecta horas),
# study = variantes A-D × semillas 0-2, después eval_occlusion.py de cada una y report_occlusion.py.
#   (nohup setsid bash scripts/cola_oclusion.sh study > /scratch/hsalomon/fr/runs/cola_oclusion.log 2>&1 < /dev/null &)
set -euo pipefail
mode=${1:?uso: cola_oclusion.sh pilot|study}
[[ "$mode" == pilot || "$mode" == study ]] || exit 2
export FR=${FR:-/scratch/hsalomon/fr}
export FR_DATA="$FR/data" FR_ARCFACE_TORCH="$FR/insightface/recognition/arcface_torch"
export WANDB_ENTITY=watch-wizards WANDB_PROJECT=face-recognition
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
# El home NFS tiene cuota de 2 GB: W&B escribe en /scratch (igual que cola_lab.sh)
export WANDB_DIR=${WANDB_DIR:-/scratch/hsalomon/cache/wandb} WANDB_CACHE_DIR=${WANDB_CACHE_DIR:-/scratch/hsalomon/cache/wandb}
export WANDB_CONFIG_DIR=${WANDB_CONFIG_DIR:-/scratch/hsalomon/cache/wandb_cfg}
export WANDB_DATA_DIR=${WANDB_DATA_DIR:-/scratch/hsalomon/cache/wandb_data}
export WANDB_ARTIFACT_DIR=${WANDB_ARTIFACT_DIR:-/scratch/hsalomon/cache/wandb_artifacts}
cd "$(dirname "$0")/.."
py=${PY:-$PWD/.venv/bin/python}   # el venv de uv del repo, como launch_lab.sh
# Los commits de figuras/evaluación no invalidan pilotos con el mismo entrenamiento.
train_rev=$(git log -1 --format=%h -- configs src/faceid/train scripts/train.py)
root="$FR/runs/occlusion-$train_rev"
mkdir -p "$root"
exec 9>"$root/queue.lock"
flock -n 9 || { echo "Cola activa"; exit 1; }
free_gpu() {
    local used
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    (( used < 4000 )) || { echo "GPU ocupada ($used MiB)"; exit 3; }
}
seeds=(0)
if [[ "$mode" == study ]]; then
    export WANDB_MODE=online
    pilot_root=${OCC_PILOT_ROOT:-$root}
    for v in a b c d; do
        test -s "$pilot_root/pilot-$v-0/duration" || { echo "Falta piloto $v en $pilot_root"; exit 1; }
    done
    seeds=(0 1 2)
fi
for seed in "${seeds[@]}"; do
    for v in a b c d; do
        out="$root/$mode-$v-$seed"
        [[ -s "$out/duration" ]] && continue
        free_gpu
        args=("run.seed=$seed" "data.num_workers=10" "wandb.log_samples=false")
        if [[ "$mode" == pilot ]]; then
            args+=("train.epochs=1" "run.variant=pilot-occ-$v" "--no-wandb")
        fi
        mkdir -p "$out"
        t=$SECONDS
        "$py" scripts/train.py --config "configs/occ_$v.yaml" "${args[@]}" --out-dir "$out" >> "$out/train.log" 2>&1
        echo "$((SECONDS-t))" > "$out/duration"
    done
done
if [[ "$mode" == pilot ]]; then
    awk '{t+=$1} END {printf "Proyección 3 semillas × 20 épocas: %.2f horas (incluye arranque/validación)\n", t/60}' "$root"/pilot-*/duration
else
    for out in "$root"/study-*; do
        [[ -s "$out/eval/metrics.json" ]] && continue
        free_gpu
        "$py" scripts/eval_occlusion.py --model "$out/ckpt/best.pt" \
            --lfw-v0 "$FR_DATA/lfw112/lfw_eval.npz" --out-dir "$out/eval"
    done
    "$py" scripts/report_occlusion.py "$root" --wandb
fi
