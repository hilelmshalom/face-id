#!/usr/bin/env bash
# Cola secuencial de corridas en el lab. Idempotente:
#   - lanza UNA corrida por vez con scripts/launch_lab.sh (W&B online en watch-wizards/face-recognition)
#   - saltea las corridas que ya terminaron bien (<out_dir>/exit_code = 0)
#   - una corrida cortada (reinicio diario de las 07:30) no deja exit_code: al relanzar la cola, train.py la
#     retoma desde ckpt/last.pt con el mismo id de W&B
#   - si la GPU está ocupada por otro usuario (launch_lab.sh sale con 3), reintenta cada 5 min
#
# Cada argumento es "config overrides". Desde la raíz del repo en el lab:
#   (nohup setsid bash scripts/cola_lab.sh "configs/mbf_adaface.yaml run.seed=0" "configs/mbf_adaface.yaml run.seed=1" \
#      > $FR/runs/cola_adaface.log 2>&1 < /dev/null &)
set -uo pipefail
cd "$(dirname "$0")/.."

export FR=${FR:-/scratch/hsalomon/fr}
export FR_DATA=${FR_DATA:-$FR/data}   # igual que launch_lab.sh: lo necesita --print-out-dir para resolver data.root
export FR_ARCFACE_TORCH=${FR_ARCFACE_TORCH:-$FR/insightface/recognition/arcface_torch}
export WANDB_DIR=${WANDB_DIR:-/scratch/hsalomon/cache/wandb}
export WANDB_CACHE_DIR=${WANDB_CACHE_DIR:-/scratch/hsalomon/cache/wandb}
export WANDB_CONFIG_DIR=${WANDB_CONFIG_DIR:-/scratch/hsalomon/cache/wandb_cfg}
# El home NFS tiene cuota de 2 GB: el staging y las descargas de artifacts van a /scratch
export WANDB_DATA_DIR=${WANDB_DATA_DIR:-/scratch/hsalomon/cache/wandb_data}
export WANDB_ARTIFACT_DIR=${WANDB_ARTIFACT_DIR:-/scratch/hsalomon/cache/wandb_artifacts}
unset WANDB_MODE   # las corridas reportables van online
PY=${PY:-$PWD/.venv/bin/python}

if [ $# -eq 0 ]; then echo "uso: cola_lab.sh \"config overrides\" ..."; exit 2; fi
COLA=("$@")

ts() { date '+%F %H:%M'; }
echo "$(ts) COLA_INICIO commit $(git rev-parse --short HEAD) $(git diff --quiet && echo limpio || echo SUCIO) en $(hostname)"

for item in "${COLA[@]}"; do
  read -ra ARGS <<< "$item"; CFG=${ARGS[0]}; OVR=("${ARGS[@]:1}")   # "config override1 override2 ..."
  OUT=$("$PY" scripts/train.py --config "$CFG" "${OVR[@]}" "run.out_root=$FR/runs" --print-out-dir)
  if [ -z "$OUT" ] || [ "${OUT:0:1}" != "/" ]; then
    echo "$(ts) ABORTO: no se pudo resolver el out_dir de '$item' (salida: '$OUT')"; exit 5
  fi
  NAME=$(basename "$OUT")
  if [ "$(cat "$OUT/exit_code" 2>/dev/null)" = "0" ]; then
    echo "$(ts) SALTEO $NAME (ya terminó)"; continue
  fi
  while true; do
    MSG=$(bash scripts/launch_lab.sh "$CFG" "${OVR[@]}" 2>&1); RC=$?
    echo "$MSG" | tail -n 2
    if [ $RC -eq 0 ]; then break; fi
    if echo "$MSG" | grep -q "ya está corriendo"; then break; fi   # la cola se relanzó con la corrida viva
    if [ $RC -eq 3 ]; then sleep 300; continue; fi                 # GPU ocupada por otro usuario
    echo "$(ts) ABORTO: launch_lab.sh salió con $RC"; exit $RC
  done
  echo "$(ts) CORRIENDO $NAME"
  while [ ! -f "$OUT/exit_code" ]; do
    sleep 60
    if [ ! -f "$OUT/exit_code" ] && ! ps -p "$(cat "$OUT/pid" 2>/dev/null || echo 0)" >/dev/null 2>&1; then
      sleep 5; [ -f "$OUT/exit_code" ] && break
      echo "$(ts) CORTADA $NAME: el proceso murió sin exit_code. Relanzar la cola la retoma desde last.pt."; exit 4
    fi
  done
  echo "$(ts) FIN $NAME exit_code=$(cat "$OUT/exit_code")"
done
echo "$(ts) COLA_ESTUDIO_LISTA"
