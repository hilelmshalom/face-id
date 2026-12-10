#!/usr/bin/env python
"""Evaluar un modelo en LFW (D0) y en LFW con la sonda degradada (D1, hipótesis primaria H1). Registra en W&B.

    # D0: LFW limpio -> acc 10-fold, AUC, EER, TAR@FAR=1e-3 y τ_LFW preregistrado (FAR=1e-3)
    python scripts/eval_lfw.py --model watch-wizards/face-recognition/mbf-arcface-afin-s0:best \
        --lfw-store $FR_DATA/lfw_112 --pairs $FR_DATA/lfw/pairs.txt

    # D1: la segunda imagen de cada par sale de un store degradado (mismo detector y norm_crop)
    python scripts/eval_lfw.py --model ... --lfw-store $FR_DATA/lfw_112 \
        --probe-store $FR_DATA/lfw_112_lowres0.125 --degradation lowres:0.125 --pairs ...

Cada evaluación es una corrida de W&B con job_type=eval, en el mismo `group` que la corrida de entrenamiento,
y declara el artifact del modelo como input (lineage: modelo -> evaluación).

Reglas: τ_LFW se fija SOLO en D0 (limpio) a FAR=1e-3 y queda preregistrado en la config; las degradaciones
reportan EER con IC95 por bootstrap de identidades. No se suben embeddings: los scores quedan en --out-dir.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faceid.train import data as fdata  # noqa: E402
from faceid.train import engine, results, tracking  # noqa: E402
from faceid.train import verification as ver  # noqa: E402


def rows_for_pairs(store: fdata.CropStore, pairs) -> tuple[np.ndarray, np.ndarray]:
    """Mapea las rutas de pairs.txt a filas del store (paths.txt). Pares con una cara no detectada -> -1."""
    if store.paths is None:
        raise SystemExit("el store de LFW necesita paths.txt (scripts/align_dataset.py --layout lfw)")
    pos = {p: i for i, p in enumerate(store.paths)}
    a = np.array([pos.get(p[0], -1) for p in pairs])
    b = np.array([pos.get(p[1], -1) for p in pairs])
    return a, b


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="artifact de W&B (entity/proyecto/nombre:alias) o .pt local")
    p.add_argument("--lfw-store", required=True)
    p.add_argument("--probe-store", default=None, help="store degradado para la 2.ª imagen de cada par (D1)")
    p.add_argument("--degradation", default="none", help="familia:nivel, p. ej. lowres:0.125 (solo etiqueta)")
    p.add_argument("--pairs", required=True)
    p.add_argument("--tau", type=float, help="umbral del mismo checkpoint preregistrado sobre LFW limpio")
    p.add_argument("--flip-tta", action="store_true")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--out-dir", default="outputs/eval")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if a.degradation == "none" and (a.tau is not None or a.probe_store):
        p.error("la calibración limpia usa dos imágenes limpias y estima su propio umbral")

    device = engine.pick_device(a.device)
    model, cfg_train, meta = results.load_model(a.model, device=str(device))
    pairs = ver.parse_lfw_pairs(a.pairs)
    clean = fdata.CropStore.open(a.lfw_store)
    probe = fdata.CropStore.open(a.probe_store) if a.probe_store else clean
    ia, _ = rows_for_pairs(clean, pairs)
    _, ib = rows_for_pairs(probe, pairs)
    ok = (ia >= 0) & (ib >= 0)
    if not ok.all():  # se reporta, no se esconde: la tasa de detección es un resultado
        print(f"[eval] {int((~ok).sum())} pares sin cara detectada: se excluyen y se registra", flush=True)

    is_clean = a.degradation == "none"
    split = "lfw" if is_clean else "d1_" + a.degradation.replace(":", "_").replace(".", "")
    name = f"eval-{cfg_train['run']['name']}-{split}"
    run = tracking.init_run({"model_ref": str(a.model), "train_config": cfg_train, "degradation": a.degradation,
                             "flip_tta": a.flip_tta, "n_pairs": len(pairs), "n_pairs_used": int(ok.sum())},
                            name=name, group=cfg_train["run"].get("group"), job_type="eval",
                            tags=["eval", split, *([cfg_train["run"].get("plan_id")] if cfg_train["run"].get("plan_id") else [])],
                            enabled=not a.no_wandb, run_dir=os.environ.get("WANDB_DIR"))
    if not a.no_wandb and not Path(a.model).exists():
        run.use_artifact(a.model)  # lineage en W&B

    fa = engine.embed(model, clean.images, device, flip_tta=a.flip_tta)
    fb = fa if probe is clean else engine.embed(model, probe.images, device, flip_tta=a.flip_tta)
    na, nb_ = ver.l2n(fa), ver.l2n(fb)
    s = (na[ia[ok]] * nb_[ib[ok]]).sum(1)
    y = np.array([q[2] for q in pairs])[ok].astype(int)
    folds = np.array([q[3] for q in pairs])[ok]
    id_a = np.array([q[0].split("/")[0] for q in pairs])[ok]
    id_b = np.array([q[1].split("/")[0] for q in pairs])[ok]

    acc, sd, _ = ver.lfw_10fold_accuracy(s, y, folds)
    rep = ver.verification_report(s, y, tau=a.tau)
    ci = ver.bootstrap_by_identity(s, y, id_a, id_b, metric="eer", n_boot=a.n_boot)
    extra = {"acc": acc, "acc_std": sd, "eer_ci_lo": ci["lo"], "eer_ci_hi": ci["hi"],
             "detect_rate": float(ok.mean())}
    tau = a.tau
    if tau is not None:
        rep["tar@tau"] = 1 - rep["frr@tau"]
    if is_clean:
        tau = ver.threshold_at_far(s, y, 1e-3)
        tracking.preregister_tau(run, tau, 1e-3)
        rep = ver.verification_report(s, y, tau=tau)
    tracking.log_report(run, split, rep, extra=extra)
    tracking.log_curves(run, split, ver.roc_points(s, y), tau=tau)
    if is_clean:  # caras de los errores: LFW es fuente pública habilitada
        rows_a, rows_b = ia[ok], ib[ok]
        tracking.log_error_table(run, split, s, y, tau, id_a, id_b, folds=folds, image_source="lfw",
                                 pair_images=lambda i: (clean.images[rows_a[i]], probe.images[rows_b[i]]))

    out = Path(a.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "scores.npz", scores=s, labels=y, folds=folds, id_a=id_a, id_b=id_b)  # local, no se sube
    print(f"[eval] {split}: acc={acc:.4f}±{sd:.4f} eer={rep['eer']:.4f} [{ci['lo']:.4f}, {ci['hi']:.4f}] "
          f"tau={tau}  scores -> {out}", flush=True)
    run.finish()


if __name__ == "__main__":
    main()
