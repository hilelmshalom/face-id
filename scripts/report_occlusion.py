"""Figura EER y contrastes pareados sobre la matriz completa del estudio."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from faceid.train import verification as ver

LEVELS = (0, 15, 30, 45)
LABELS = {"A": "MobileFaceNet", "B": "Autoatención", "C": "Decoder auxiliar", "D": "Máscara activa"}


def eer(scores, y, weights=None):
    return ver.eer(*ver.roc_points(scores, y, weights))[0]


def paired_deltas(a, b, bootstrap):
    # Mismos sorteos de identidades para ambos modelos y las tres semillas.
    scores_a, scores_b = [], []
    with np.load(a[0]) as ref:
        left, right, y = ref["left"], ref["right"], ref["labels"]
        common = {key: ref[key] for key in ("left", "right", "labels", "folds", "keys", "boxes")}
    for paths, scores in ((a, scores_a), (b, scores_b)):
        for path in paths:
            with np.load(path) as data:
                if any(not np.array_equal(data[k], v) for k, v in common.items()):
                    raise ValueError(f"Distintos pares, folds o máscaras en {path}")
                scores.append(data["scores"])
    def differences(w):
        return np.array([eer(sb, y, w) - eer(sa, y, w) for sa, sb in zip(scores_a, scores_b)])
    paired = differences(None)
    id_a = [k.split("/")[0] for k in left]
    id_b = [k.split("/")[0] for k in right]
    ci = ver.bootstrap_by_identity(scores_a[0], y, id_a, id_b,
                                  metric=lambda s, labels, w: differences(w).mean(), n_boot=bootstrap)
    return {"delta_pp": 100 * ci["point"], "lo95_pp": 100 * ci["lo"], "hi95_pp": 100 * ci["hi"],
            "sd_seeds_pp": 100 * paired.std(ddof=1)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="subcarpetas study-{a,b,c,d}-{0,1,2}/eval")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--wandb", action="store_true", help="publicar la figura y estadísticas agregadas del estudio")
    args = p.parse_args()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    points, paths = [], {}
    source = None
    for (v, label), marker in zip(LABELS.items(), ("o", "s", "^", "D")):
        curves = []
        paths[v] = []
        for seed in range(3):
            out = args.root / f"study-{v.lower()}-{seed}" / "eval"
            report = json.loads((out / "metrics.json").read_text())
            if report["variant"] != f"OCC-{v}" or report["seed"] != seed:
                raise ValueError(f"Variante o semilla incorrecta en {out}")
            source = source or report["source_sha256"]
            if report["source_sha256"] != source:
                raise ValueError("Las evaluaciones usan distinta versión de LFW")
            metrics = report["metrics"]
            paths[v].append(out / "scores_30.npz")
            curves.append([100 * metrics[str(level)]["eer"] for level in LEVELS])
            for level in LEVELS:
                m = metrics[str(level)]
                points.append({"variant": v, "seed": seed, "coverage": level, "eer": m["eer"],
                               "tau": report["tau"], "tar": m["tar@tau"], "far": m["far@tau"],
                               "mask_iou": m.get("mask_iou"), **report["benchmark"]})
        avg, sd = np.mean(curves, axis=0), np.std(curves, axis=0, ddof=1)
        ax.errorbar(LEVELS, avg, yerr=sd, marker=marker, capsize=3, label=label)
    contrasts = {f"{b}-{a}": paired_deltas(paths[a], paths[b], args.n_boot)
                 for a, b in (("A", "B"), ("A", "C"), ("A", "D"), ("C", "D"))}
    ax.set(xlabel="Área ocluida de la sonda (%)", ylabel="EER (%)", xticks=LEVELS,
           title="Verificación en LFW · media ± DE de tres semillas")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(args.root / "eer_occlusion.svg")
    with (args.root / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=points[0])
        w.writeheader()
        w.writerows(points)
    (args.root / "delta_eer_30.json").write_text(json.dumps(contrasts, indent=2))
    if args.wandb:
        import wandb

        from faceid.train import tracking
        with tracking.init_run({"lfw_sha256": source, "n_boot": args.n_boot, "primary_percent": 30},
                               name="occlusion-architecture-report", job_type="report", tags=["occlusion"]) as run:
            art = wandb.Artifact("occlusion-architecture-report", type="report")
            for filename in ("eer_occlusion.svg", "metrics.csv", "delta_eer_30.json"):
                art.add_file(str(args.root / filename))
            run.log_artifact(art)
            run.log({"eer_por_cobertura": wandb.Image(fig)})
    plt.close(fig)


if __name__ == "__main__":
    main()
