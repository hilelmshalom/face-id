#!/usr/bin/env python
"""Entrenar un modelo de reconocimiento facial y registrarlo en W&B.

    python scripts/train.py --config configs/mbf_arcface.yaml                       # semilla 0
    python scripts/train.py --config configs/mbf_arcface.yaml run.seed=1             # override estilo clave=valor
    python scripts/train.py --config configs/smoke_synth.yaml --no-wandb             # smoke local, sin W&B
    WANDB_MODE=offline python scripts/train.py --config ...                          # sin red; `wandb sync` después

En el lab NO se llama directo: se lanza desacoplado con scripts/launch_lab.sh (nohup setsid, log, pid, exit_code).

W&B es obligatorio: sin --no-wandb y sin WANDB_ENTITY, el script se niega a arrancar (tracking.init_run).
--no-wandb deja una marca en la config local (`wandb.enabled: false`) para que nadie la confunda con una
corrida del estudio.

Retomar: si <out_dir>/ckpt/last.pt existe, retoma desde ahí (épocas, optimizador, scheduler, mejor val/eer)
y reabre la misma corrida de W&B con el id guardado en <out_dir>/wandb_run_id.txt. Para empezar de cero: --fresh.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # funciona aunque no se haya hecho `pip install -e .`

from faceid.train import config as fconfig  # noqa: E402
from faceid.train import engine, tracking  # noqa: E402


def resolve_names(cfg: dict) -> None:
    r, m, l, d = cfg["run"], cfg["model"], cfg["loss"], cfg["data"]
    loss = l["kind"] + (f"-{r['variant']}" if r.get("variant") else "")
    if not r.get("name"):
        r["name"] = tracking.run_name(m["backbone"], loss, d.get("align", "afin"), int(r["seed"]))
    if not r.get("group"):
        r["group"] = r["name"].rsplit("-s", 1)[0]
    if d.get("kind") == "memmap" and isinstance(d.get("root"), str):
        d["root"] = os.path.expandvars(d["root"])
        if "$" in d["root"]:
            raise SystemExit(f"data.root tiene variables sin definir: {d['root']} (definí FR_DATA o pasá data.root=...)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("overrides", nargs="*", help="seccion.clave=valor (YAML), p. ej. train.lr=0.05 run.seed=1")
    p.add_argument("--out-dir", default=None, help="por defecto <run.out_root>/<run.name>")
    p.add_argument("--fresh", action="store_true", help="ignorar last.pt y wandb_run_id.txt (borra el out_dir)")
    p.add_argument("--no-wandb", action="store_true", help="solo para smoke/debug: la corrida NO queda registrada")
    p.add_argument("--print-out-dir", action="store_true", help="imprime el out_dir resuelto y sale (lo usa launch_lab.sh)")
    a = p.parse_args()

    cfg = fconfig.load_config(a.config, a.overrides)
    resolve_names(cfg)
    if a.no_wandb:
        cfg["wandb"]["enabled"] = False
    out_dir = Path(a.out_dir or Path(os.path.expandvars(cfg["run"]["out_root"])) / cfg["run"]["name"])
    if a.print_out_dir:
        print(out_dir.resolve())
        return
    if a.fresh and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fconfig.dump_config(cfg, out_dir / "config.yaml")

    id_file = out_dir / "wandb_run_id.txt"
    run_id = id_file.read_text().strip() if id_file.exists() else None
    tags = [*cfg["run"].get("tags", []), *([cfg["run"]["plan_id"]] if cfg["run"].get("plan_id") else [])]
    run = tracking.init_run(cfg, name=cfg["run"]["name"], group=cfg["run"]["group"],
                            job_type=cfg["wandb"].get("job_type", "train"), tags=sorted(set(tags)),
                            enabled=cfg["wandb"]["enabled"], mode=cfg["wandb"].get("mode"),
                            run_dir=os.environ.get("WANDB_DIR"), run_id=run_id, resume="allow" if run_id else None)
    if cfg["wandb"]["enabled"] and getattr(run, "id", None):
        id_file.write_text(run.id)
    print(f"[train] {cfg['run']['name']}  out={out_dir}  wandb={getattr(run, 'url', None)}", flush=True)
    try:
        summary = engine.fit(cfg, run, out_dir, resume=not a.fresh)
        print(f"[train] listo: best={summary['best']}", flush=True)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
