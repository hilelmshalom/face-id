"""Leer resultados de W&B desde los notebooks (sin reentrenar nada).

Flujo: el script corre en el lab y registra -> el notebook pregunta a W&B qué corrió y con qué config ->
grafica / compara semillas / baja el checkpoint `best` para evaluar o visualizar embeddings.

    from faceid.train import results
    df = results.runs_table(filters={"tags": "A"})                 # 1 fila por corrida: config + summary
    h  = results.history(df.path[0], keys=["val/eer"])            # curva por época
    results.seeds_table(df, metric="val/eer", by=["loss.kind"])   # media ± desvío entre semillas
    model, cfg, meta = results.load_model("watch-wizards/face-recognition/mbf-arcface-afin-s0:best")

Entity y proyecto salen de WANDB_ENTITY / WANDB_PROJECT (los mismos que usa tracking.init_run).
Nota sandbox: los escalares vienen por la API; bajar Artifacts necesita acceso al bucket de W&B
(docs/wandb_setup.md, "Por qué aparece storage.googleapis.com"). Desde tu notebook y desde el lab anda.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .tracking import DEFAULT_PROJECT


def _api():
    import wandb

    return wandb.Api(timeout=60)


def project_path(entity: str | None = None, project: str | None = None) -> str:
    entity = entity or os.environ.get("WANDB_ENTITY")
    if not entity:
        raise RuntimeError("Falta WANDB_ENTITY (p. ej. watch-wizards). Cargá el .env (ver .env.example).")
    return f"{entity}/{project or os.environ.get('WANDB_PROJECT') or DEFAULT_PROJECT}"


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def runs_table(filters: Mapping[str, Any] | None = None, *, entity: str | None = None, project: str | None = None,
               job_type: str | None = None, summary_keys: Sequence[str] | None = None) -> pd.DataFrame:
    """Una fila por corrida con config aplanada (`loss.kind`, `train.lr`...) y summary (`val/eer`...).

    `filters` usa la sintaxis de MongoDB de la API de W&B, p. ej. {"tags": "A"}, {"config.loss.kind": "arcface"},
    {"state": "finished"}.
    """
    f = dict(filters or {})
    if job_type:
        f["jobType"] = job_type
    rows = []
    for r in _api().runs(project_path(entity, project), filters=f):
        summ = {k: v for k, v in r.summary._json_dict.items() if not k.startswith("_")}
        if summary_keys is not None:
            summ = {k: summ.get(k) for k in summary_keys}
        rows.append({"path": "/".join(r.path), "name": r.name, "group": r.group, "state": r.state,
                     "job_type": r.job_type, "tags": list(r.tags), "created": r.created_at, "url": r.url,
                     **_flatten({k: v for k, v in r.config.items() if not k.startswith("_")}), **summ})
    return pd.DataFrame(rows)


def history(run_path: str, keys: Iterable[str] = ("val/eer",), x: str = "epoch") -> pd.DataFrame:
    """Historia completa (sin muestreo) de unas métricas contra `x` (epoch o step)."""
    keys = list(keys)
    run = _api().run(run_path)
    try:  # historia completa: W&B la sirve desde su bucket (puede estar bloqueado en redes restringidas)
        rows = [r for r in run.scan_history(keys=[x, *keys])]
        df = pd.DataFrame(rows)
    except Exception:  # noqa: BLE001 -- fallback por la API (GraphQL), muestreado a <= 10k puntos: alcanza para curvas por época
        df = run.history(keys=keys, x_axis=x, samples=10_000, pandas=True)
    if df is None or not len(df):
        return pd.DataFrame(columns=[x, *keys])
    return df.sort_values(x).reset_index(drop=True)


def seeds_table(df: pd.DataFrame, metric: str, by: Sequence[str]) -> pd.DataFrame:
    """Media ± desvío (ddof=1) de `metric` entre semillas, agrupando por `by` (regla de oro 3)."""
    from .verification import seeds_summary

    out = []
    for keys, g in df.dropna(subset=[metric]).groupby(list(by)):
        s = seeds_summary(g[metric].to_numpy())
        out.append({**dict(zip(by, keys if isinstance(keys, tuple) else (keys,))), **s, "runs": list(g["name"])})
    return pd.DataFrame(out)


def download_artifact(ref: str, root: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Baja un artifact (`entity/proyecto/nombre:alias`). Devuelve (carpeta local, metadata)."""
    art = _api().artifact(ref)
    d = Path(art.download(root=str(root) if root else None))
    return d, dict(art.metadata)


def load_model(ref_or_path: str | Path, device: str = "cpu"):
    """Backbone listo para inferencia desde un artifact de W&B o un .pt local. Devuelve (modelo, config, metadata)."""
    from .models import load_backbone

    p = Path(ref_or_path)
    meta: dict[str, Any] = {}
    if not p.exists():
        d, meta = download_artifact(str(ref_or_path))
        pts = sorted(d.glob("*.pt"))
        if not pts:
            raise FileNotFoundError(f"el artifact {ref_or_path} no tiene .pt")
        p = pts[0]
    model, cfg = load_backbone(p, map_location=device)
    return model.to(device), cfg, meta
