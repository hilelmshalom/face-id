"""Tabla de resultados y contrastes del paper, desde los scores por par de datos/eval.

    .venv/bin/python paper/analisis.py [--n-boot 1000]

Escribe datos/resultados.csv (media y desvío entre semillas) y datos/contrastes.json (diferencias de EER con IC95,
bootstrap pareado por identidad). Las corridas que todavía no están se informan y se saltean.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI.parent / "src"), str(AQUI.parent / "scripts")]
from faceid.train import verification as ver
from report_occlusion import paired_deltas

EVAL = AQUI / "datos/eval"
NIVELES = (0, 15, 30, 45)
STUDY = "occlusion-23eea94/study-{v}-{{s}}"
MODELOS = {  # clave -> (patrón de carpeta, semillas)
    "triplet": ("mbf-triplet-afin-s{s}", 3), "softmax": ("mbf-softmax-afin-s{s}", 3),
    "cosface": ("mbf-cosface-afin-s{s}", 3), "m000": ("mbf-arcface-m000-afin-s{s}", 3),
    "m020": ("mbf-arcface-m020-afin-s{s}", 3), "m035": ("mbf-arcface-m035-afin-s{s}", 3),
    "adaface": ("mbf-adaface-afin-s{s}", 3), "magface": ("mbf-magface-afin-s{s}", 3),
    "m050": ("mbf-arcface-afin-s{s}", 3), "triplet40": ("mbf-triplet-40ep-afin-s{s}", 1),
    "ms1mv2": ("mbf-arcface-ms1mv2-afin-s{s}", 3), "cnn4": ("tiny-arcface-afin-s{s}", 3),
    "r18": ("r18-arcface-afin-s{s}", 3), "r34": ("r34-arcface-afin-s{s}", 3), "r50": ("r50-arcface-afin-s{s}", 3),
    "r18_softmax": ("r18-softmax-afin-s{s}", 3), "r18_triplet": ("r18-triplet-afin-s{s}", 3),
    "cx": ("convnext_t-arcface-mwarm-afin-s{s}", 1), "cx_k3": ("convnext_bn_k3-arcface-mwarm-afin-s{s}", 1),
    "cx_k5": ("convnext_bn_k5-arcface-mwarm-afin-s{s}", 1),
    "occ_m000": ("mbf-arcface-occ-m000-afin-s{s}", 3), "occ_m020": ("mbf-arcface-occ-m020-afin-s{s}", 3),
    "occ_m035": ("mbf-arcface-occ-m035-afin-s{s}", 3), "occ_m050": (STUDY.format(v="a"), 3),
    "occ_mo": ("mbf-arcface_occ-occ-mo-afin-s{s}", 3), "occ_b": (STUDY.format(v="b"), 3),
    "occ_c": (STUDY.format(v="c"), 3), "occ_d": (STUDY.format(v="d"), 3),
    "occ_r18": ("r18-arcface-occ-r18-afin-s{s}", 3), "occ_r50": ("r50-arcface-occ-r50-afin-s{s}", 3),
}
CONTRASTES = [  # (nombre, A, B, nivel): EER(B) - EER(A), en puntos porcentuales
    ("softmax-m050", "m050", "softmax", 0), ("triplet-m050", "m050", "triplet", 0), ("cosface-m050", "m050", "cosface", 0),
    ("adaface-m050", "m050", "adaface", 0), ("magface-m050", "m050", "magface", 0),
    ("H1a softmax-m000", "m000", "softmax", 0), ("H1b m000-m050", "m050", "m000", 0),
    ("m020-m050", "m050", "m020", 0), ("m035-m050", "m050", "m035", 0),
    ("sin oclusion m050-m020", "m020", "m050", 30), ("H2 m050-m020", "occ_m020", "occ_m050", 30),
    ("H3 mo-m035", "occ_m035", "occ_mo", 30), ("H3b mo-m050", "occ_m050", "occ_mo", 30),
    ("H3c mo-m050", "occ_m050", "occ_mo", 0), ("mo-m035 limpio", "occ_m035", "occ_mo", 0),
    ("entrenar con oclusion", "m050", "occ_m050", 30), ("costo en limpio", "m050", "occ_m050", 0),
    ("B-A", "occ_m050", "occ_b", 30), ("C-A", "occ_m050", "occ_c", 30), ("D-A", "occ_m050", "occ_d", 30),
    ("r50-mbf", "m050", "r50", 0), ("r50-mbf con oclusion", "occ_m050", "occ_r50", 30),
]


def rutas(clave, nivel):
    patron, n = MODELOS[clave]
    return [EVAL / patron.format(s=s) / f"eval/scores_{nivel}.npz" for s in range(n)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    filas, falta = [], []
    for clave in MODELOS:
        for nivel in NIVELES:
            r = rutas(clave, nivel)
            if not all(x.exists() for x in r):
                falta.append(clave)
                break
            m = []
            for x in r:
                z = np.load(x)
                rep = ver.verification_report(z["scores"], z["labels"])
                # los scores recalculados tienen que dar el EER que registró el laboratorio
                ref = json.loads((x.parent / "metrics.json").read_text())["metrics"][str(nivel)]["eer"]
                assert abs(rep["eer"] - ref) < 1e-9, (x, rep["eer"], ref)
                acc = ver.lfw_10fold_accuracy(z["scores"], z["labels"], z["folds"])[0] if nivel == 0 else np.nan
                m.append([rep["eer"], rep["tar@far=0.001"], rep["tar@far=0.01"], rep["auc"], acc])
            m = 100 * np.array(m)
            sd = m.std(0, ddof=1) if len(m) > 1 else np.full(5, np.nan)
            fila = {"modelo": clave, "oclusion": nivel, "n": len(m)}
            for j, k in enumerate(("eer", "tar3", "tar2", "auc", "acc")):
                fila[k], fila[k + "_sd"] = round(m[:, j].mean(), 4), round(sd[j], 4)
            fila["eer_semillas"] = " ".join(f"{v:.3f}" for v in m[:, 0])
            filas.append(fila)
    with open(AQUI / "datos/resultados.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, filas[0])
        w.writeheader()
        w.writerows(filas)
    for f in filas:
        if f["oclusion"] in (0, 30):
            print(f"{f['modelo']:12s} {f['oclusion']:2d}% n={f['n']} EER {f['eer']:6.2f}±{f['eer_sd']:.2f} "
                  f"TAR3 {f['tar3']:.2f}±{f['tar3_sd']:.2f} ACC {f['acc']:.2f} [{f['eer_semillas']}]")
    res = {}
    for nombre, ca, cb, nivel in CONTRASTES:
        if ca in falta or cb in falta:
            continue
        res[nombre] = {"A": ca, "B": cb, "oclusion": nivel, **paired_deltas(rutas(ca, nivel), rutas(cb, nivel), a.n_boot)}
        d = res[nombre]
        print(f"{nombre:26s} {nivel:2d}% {d['delta_pp']:+.2f} [{d['lo95_pp']:+.2f}; {d['hi95_pp']:+.2f}]", flush=True)
    (AQUI / "datos/contrastes.json").write_text(json.dumps(res, indent=1))
    print("faltan:", sorted(set(falta)) or "ninguna")


if __name__ == "__main__":
    main()
