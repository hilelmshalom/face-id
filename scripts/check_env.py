"""Chequeo rápido del entorno: Python, torch/CUDA, GPU, datos y wandb.

Uso: uv run python scripts/check_env.py   (sale con código 1 si falta GPU o FACEID_DATA)
"""

import netrc
import os
import shutil
import sys
from pathlib import Path

import torch

# .env mínimo: KEY=VALUE por línea; no pisa variables ya exportadas
env_file = Path(__file__).resolve().parents[1] / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), os.path.expanduser(value.strip()))

ok = True
print(f"python      {sys.version.split()[0]}")
print(f"torch       {torch.__version__} (CUDA {torch.version.cuda})")

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"gpu         {torch.cuda.get_device_name(0)}  {free / 2**30:.1f}/{total / 2**30:.1f} GiB libres")
else:
    print("gpu         NO DISPONIBLE")
    ok = False

data = os.environ.get("FACEID_DATA", "")
if data and Path(data).is_dir():
    print(f"FACEID_DATA {data}  ({shutil.disk_usage(data).free / 2**30:.0f} GiB libres)")
else:
    print(f"FACEID_DATA no existe: {data!r} (definir en .env y crear la carpeta)")
    ok = False

try:
    hosts = netrc.netrc().hosts
except (FileNotFoundError, netrc.NetrcParseError):
    hosts = {}
has_wandb = "WANDB_API_KEY" in os.environ or any("wandb" in h for h in hosts)
print(f"wandb       {'credenciales OK' if has_wandb else 'sin credenciales (correr: uv run wandb login)'}"
      f"  -> {os.environ.get('WANDB_ENTITY', '?')}/{os.environ.get('WANDB_PROJECT', '?')}")

sys.exit(0 if ok else 1)
