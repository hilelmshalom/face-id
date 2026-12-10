#!/usr/bin/env bash
# Lanzar una corrida DESACOPLADA en lab-s004 (RTX 4090). Se ejecuta EN el host del lab, desde la raíz del repo.
#
#   bash scripts/launch_lab.sh configs/mbf_arcface.yaml run.seed=1
#   bash scripts/launch_lab.sh --status configs/mbf_arcface.yaml run.seed=1   # un chequeo: pid, exit_code, log, GPU
#   bash scripts/launch_lab.sh --kill   configs/mbf_arcface.yaml run.seed=1   # mata SOLO el grupo que lanzaste vos
#
# Qué hace:
#   1. sourcea $FR/env.sh (caches en /scratch) y fija W&B en watch-wizards/face-recognition
#      (el env.sh del lab trae WANDB_ENTITY=rags-sailors: acá se pisa a propósito)
#   2. chequea la GPU: si ya hay más de FR_MAX_USED_MB de VRAM en uso, no lanza (GPU compartida)
#   3. nohup setsid ... < /dev/null &  -> sobrevive al cierre de la conexión SSH
#   4. pid y exit_code en <out_dir>/, log en <out_dir>/train.log
# Retomar tras el reinicio de las 07:30: correr el MISMO comando; train.py retoma desde last.pt.
# Nunca `tail -f` (límite de 2 conexiones SSH): usar --status.
set -euo pipefail

MODE=launch
case "${1:-}" in --status) MODE=status; shift;; --kill) MODE=kill; shift;; esac
CFG=${1:?uso: launch_lab.sh [--status|--kill] <config.yaml> [overrides...]}
shift
OVR=("$@")

export FR=${FR:-/scratch/hsalomon/fr}
if [ -f "$FR/env.sh" ]; then source "$FR/env.sh"; fi
export WANDB_ENTITY=watch-wizards WANDB_PROJECT=face-recognition
export FR_DATA=${FR_DATA:-$FR/data} PYTHONUNBUFFERED=1
PY=${PY:-$PWD/.venv/bin/python}   # el venv de uv del repo (uv sync)
if [ ! -x "$PY" ]; then echo "NOVENV: no existe $PY (correr uv sync en la raíz del repo)"; exit 2; fi

OUT=$("$PY" scripts/train.py --config "$CFG" "${OVR[@]}" "run.out_root=$FR/runs" --print-out-dir)
mkdir -p "$OUT"

if [ "$MODE" = status ]; then
  if [ -f "$OUT/pid" ] && ps -p "$(cat "$OUT/pid")" -o pid,etime,stat --no-headers; then :; else echo NOT_RUNNING; fi
  echo "exit_code: $(cat "$OUT/exit_code" 2>/dev/null || echo '-')"
  tail -n 15 "$OUT/train.log" 2>/dev/null || true
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
  exit 0
fi
if [ "$MODE" = kill ]; then
  kill -- "-$(cat "$OUT/pid")" && echo "killed group $(cat "$OUT/pid")"
  exit 0
fi

if [ -f "$OUT/pid" ] && ps -p "$(cat "$OUT/pid")" >/dev/null 2>&1; then
  echo "ya está corriendo (pid $(cat "$OUT/pid")): $OUT"; exit 1
fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED:-0}" -gt "${FR_MAX_USED_MB:-4000}" ]; then
  echo "GPU ocupada: ${USED} MiB en uso (> FR_MAX_USED_MB=${FR_MAX_USED_MB:-4000}). No lanzo."
  nvidia-smi
  exit 3
fi
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "AVISO: árbol sucio; el commit registrado en W&B no reproduce esta corrida"
fi

rm -f "$OUT/exit_code"
# Los argumentos van como parámetros posicionales de bash -c (sin re-quotear a mano).
nohup setsid bash -c '"$@"; echo $? > "$0/exit_code"' "$OUT" \
  "$PY" scripts/train.py --config "$CFG" "${OVR[@]}" "run.out_root=$FR/runs" \
  >> "$OUT/train.log" 2>&1 < /dev/null &
echo $! > "$OUT/pid"
echo "launched $(basename "$OUT") pid $(cat "$OUT/pid") log $OUT/train.log"
