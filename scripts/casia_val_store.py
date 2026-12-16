"""CASIA validación en el formato de lfw_eval.npz, para evaluarla con scripts/eval_occlusion.py sin cambiarlo.

    uv run python scripts/casia_val_store.py --out $FR_DATA/casia_val_eval.npz

Usa las identidades de validación del entrenamiento (configs/base.yaml) y sus 3.000 pares genuinos, con 100.000
impostores sorteados (semilla 0) como pedía docs/diseno_experimentos.md: con los 3.000 de val/, FAR=1e-3 son 3 pares.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from faceid.train import config, data

N_IMPOSTORES = 100_000


def impostores(labels, n, seed=0):
    """n pares distintos (i < j) de personas distintas."""
    rng = np.random.default_rng(seed)
    p = np.sort(rng.integers(len(labels), size=(4 * n, 2)), axis=1)
    p = np.unique(p[labels[p[:, 0]] != labels[p[:, 1]]], axis=0)
    return p[np.sort(rng.choice(len(p), n, replace=False))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = config.load_config(ROOT / "configs/base.yaml")
    cfg["data"]["root"] = os.path.expandvars(cfg["data"]["root"])
    D = data.build(cfg)
    va, y = D["val_idx"], D["store"].labels[D["val_idx"]]
    g = D["val_pairs"][D["val_pairs"][:, 2] == 1][:, :2]
    i = impostores(y, N_IMPOSTORES)
    assert (y[g[:, 0]] == y[g[:, 1]]).all() and (y[i[:, 0]] != y[i[:, 1]]).all() and len(np.unique(i, axis=0)) == len(i)
    pares = np.concatenate([g, i])
    np.savez(a.out, images=np.asarray(D["store"].images[va]), channel_order="RGB",
             keys=np.array([f"{c}/{k}" for c, k in zip(y, va)]), ia=pares[:, 0], ib=pares[:, 1],
             label=np.r_[np.ones(len(g), int), np.zeros(len(i), int)], fold=np.zeros(len(pares), int))
    print(f"{a.out}: {len(va)} fotos, {len(np.unique(y))} personas, {len(g)} genuinos, {len(i)} impostores")


if __name__ == "__main__":
    main()
