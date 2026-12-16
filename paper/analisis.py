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
from report_occlusion import paired_deltas

from faceid.train import verification as ver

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
CONTRASTES_VAL = [  # los mismos, en las 211 personas de validación de CASIA
    ("val sin oclusion m050-m020", "m020", "m050", 30), ("val H2 m050-m020", "occ_m020", "occ_m050", 30),
    ("val H3 mo-m035", "occ_m035", "occ_mo", 30), ("val H3b mo-m050", "occ_m050", "occ_mo", 30),
    ("val H3c mo-m050", "occ_m050", "occ_mo", 0),
    ("val H1a softmax-m000", "m000", "softmax", 0), ("val H1b m000-m050", "m050", "m000", 0),
]


def rutas(clave, nivel, carpeta="eval"):
    patron, n = MODELOS[clave]
    return [EVAL / patron.format(s=s) / carpeta / f"scores_{nivel}.npz" for s in range(n)]


def media(clave, nivel, carpeta):
    """EER y TAR@FAR=1e-3 (%), media y desvío entre semillas."""
    reps = []
    for r in rutas(clave, nivel, carpeta):
        with np.load(r) as z:
            rep = ver.verification_report(z["scores"], z["labels"])
        reps.append([rep["eer"], rep["tar@far=0.001"]])
    m = 100 * np.array(reps)
    return dict(zip(("eer", "tar3", "eer_sd", "tar3_sd"), [*m.mean(0), *m.std(0, ddof=1)]))


def con_tau_de_validacion(clave):
    """FAR y TAR (%) en LFW limpio con el umbral que da FAR=1e-3 en CASIA validación, sin mirar LFW."""
    v = []
    for rv, rl in zip(rutas(clave, 0, "eval_val"), rutas(clave, 0)):
        with np.load(rv) as z:
            tau = ver.threshold_at_far(z["scores"], z["labels"])
        with np.load(rl) as z:
            far, frr = ver.far_frr_at(z["scores"], z["labels"], tau)
        v.append([tau, 100 * far, 100 * (1 - frr)])
    return dict(zip(("tau", "far", "tar", "tau_sd", "far_sd", "tar_sd"), [*np.mean(v, 0), *np.std(v, 0, ddof=1)]))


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
    for nombre, ca, cb, nivel, carpeta in [(*c, "eval") for c in CONTRASTES] + [(*c, "eval_val") for c in CONTRASTES_VAL]:
        if ca in falta or cb in falta:
            continue
        res[nombre] = {"A": ca, "B": cb, "oclusion": nivel,
                       **paired_deltas(rutas(ca, nivel, carpeta), rutas(cb, nivel, carpeta), a.n_boot)}
        d = res[nombre]
        print(f"{nombre:26s} {nivel:2d}% {d['delta_pp']:+.2f} [{d['lo95_pp']:+.2f}; {d['hi95_pp']:+.2f}]", flush=True)
    (AQUI / "datos/contrastes.json").write_text(json.dumps(res, indent=1))
    en_val = [k for k in MODELOS if all(r.exists() for r in rutas(k, 30, "eval_val"))]
    extra = {"val": {k: {n: media(k, n, "eval_val") for n in (0, 30)} for k in en_val},
             "tau": {k: con_tau_de_validacion(k) for k in en_val},
             "last": {k: media(k, 0, "eval_last") for k in ("m050", "softmax", "triplet")}}
    (AQUI / "datos/extra.json").write_text(json.dumps(extra, indent=1))
    for k in en_val:
        v, t = extra["val"][k], extra["tau"][k]
        print(f"{k:9s} val EER {v[0]['eer']:5.2f} / 30% {v[30]['eer']:5.2f} TAR3 {v[0]['tar3']:.1f} / {v[30]['tar3']:.1f} | "
              f"LFW con tau val: tau {t['tau']:.3f} FAR {t['far']:.3f}±{t['far_sd']:.3f} TAR {t['tar']:.2f}±{t['tar_sd']:.2f}")
    print("last.pt:", extra["last"])
    print("faltan:", sorted(set(falta)) or "ninguna")


if __name__ == "__main__":
    main()
