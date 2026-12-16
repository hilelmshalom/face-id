"""Figuras del paper en PDF vectorial, desde datos/. Las que dependen de corridas que faltan se saltean.

    .venv/bin/python paper/figuras.py
"""
import csv
import json
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import analisis  # deja src/ y scripts/ en el path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from faceid.train import verification as ver

AQUI = Path(__file__).resolve().parent
FIGS, POSTER = AQUI / "figs", AQUI.parent / "notebooks/figs_poster"
FIGS.mkdir(exist_ok=True)
COL, DOBLE = 3.49, 7.14  # pulgadas: 88,6 y 181,3 mm
AZUL, NARANJA, VERDE, VIOLETA, GRIS = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#555555"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4, "pdf.fonttype": 42,
                     "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.5, "legend.frameon": False})


def coma(x, d=1):
    return f"{round(x, d) + 0.0:.{d}f}".replace(".", ",").replace("-", "−")  # + 0.0 evita "-0,00"


def guardar(fig, nombre):
    fig.savefig(FIGS / f"{nombre}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIGS / f"{nombre}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)  # solo para revisar
    plt.close(fig)
    print("ok", nombre)


def pipeline():
    pasos = [("foto", "Entrada"), ("deteccion", "Detección"),
             ("recorte", "Alineación"), ("embedding", "Embedding")]
    fig, axs = plt.subplots(1, 5, figsize=(DOBLE, 1.62), gridspec_kw={"width_ratios": [1, 1, 1, 1.5, 1.5], "wspace": 0.22})
    for ax, (k, t) in zip(axs, pasos):
        ax.imshow(Image.open(POSTER / f"pipe_{k}.png").convert("RGB"), interpolation="nearest")
        ax.set_title(t, fontsize=8, pad=3)
    axs[4].set_title("Comparación", fontsize=8, pad=3)
    axs[4].text(0.5, 0.66, r"$\cos\theta=\hat f_1\cdot\hat f_2$", ha="center", va="center", fontsize=10)
    axs[4].text(0.5, 0.3, r"$\geq\tau$: misma persona", ha="center", va="center", fontsize=7.5)
    axs[4].set(xlim=(0, 1), ylim=(0, 1))
    axs[4].set_box_aspect(0.5)  # misma caja que el embedding
    for i, ax in enumerate(axs):
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(i == 4); s.set_color("#999999")
    fig.canvas.draw()
    for a, b in pairwise(axs):
        x0, x1 = a.get_position().x1, b.get_position().x0
        y = (axs[0].get_position().y0 + axs[0].get_position().y1) / 2
        fig.add_artist(matplotlib.patches.FancyArrowPatch((x0 + .002, y), (x1 - .002, y), transform=fig.transFigure,
                                                          arrowstyle="-|>", mutation_scale=7, color=GRIS, lw=1))
    guardar(fig, "pipeline")


def margen():
    t = np.linspace(0, np.pi, 500)
    f = lambda m: np.where(t + m <= np.pi, np.cos(t + m), np.cos(t) - m * np.sin(m))
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw={"wspace": 0.42})
    for y, c, ls, lab in ((f(0), GRIS, "-", "$m=0$"), (np.cos(t) - .35, NARANJA, "--", "CosFace 0,35"),
                          (f(.5), AZUL, "-", "ArcFace 0,5")):
        a.plot(np.degrees(t), y, color=c, ls=ls, label=lab)
    a.set(xlim=(0, 150), ylim=(-1.4, 1.05), xticks=(0, 60, 120), xlabel=r"$\theta_y$ (grados)", ylabel="logit correcto / $s$")
    a.yaxis.set_major_formatter(lambda v, _: coma(v))
    a.legend(loc="lower left", fontsize=6.8, handlelength=1.5, borderaxespad=0.1, labelspacing=0.2)
    o = np.linspace(0, .5, 200)
    b.axhline(.5, color=AZUL, ls="-"); b.axhline(.35, color=NARANJA, ls="--")
    b.plot(100 * o, .5 * np.clip(1 - o / .4, 0, None), color=VIOLETA, lw=1.8)
    b.text(50, .515, "$m=0{,}5$", ha="right", va="bottom", fontsize=7.5)
    b.text(50, .365, "$m=0{,}35$ (control)", ha="right", va="bottom", fontsize=7.5)
    b.text(22, .255, "$m(o)$", fontsize=8.5)
    b.set(xlim=(0, 50), ylim=(0, .6), xticks=(0, 20, 40), yticks=(0, .2, .4, .6), xlabel="cara tapada, $o$ (%)", ylabel="margen (rad)")
    b.set_yticklabels(["0", "0,2", "0,4", "0,6"])
    for ax, l in ((a, "(a)"), (b, "(b)")):
        ax.set_title(l, fontsize=8, pad=3)
    guardar(fig, "margen")


def roc():
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    x = np.logspace(-3, -0.3, 200)
    for k, lab, c, ls in (("triplet", "Triplet", VERDE, "-."), ("softmax", "Softmax", NARANJA, "--"),
                          ("cosface", "CosFace", VIOLETA, ":"), ("m050", "ArcFace", AZUL, "-")):
        ys = []
        for r in analisis.rutas(k, 0):
            z = np.load(r)
            far, tar, _ = ver.roc_points(z["scores"], z["labels"])
            ys.append(100 * tar[np.searchsorted(far, x + 1e-12, side="right") - 1])
        ys = np.array(ys)
        ax.fill_between(100 * x, ys.min(0), ys.max(0), color=c, alpha=.15, lw=0)
        ax.plot(100 * x, ys.mean(0), color=c, ls=ls, label=lab)
    ax.set(xscale="log", xlim=(.1, 50), ylim=(86, 100.3), xlabel="FAR (%)", ylabel="TAR (%)", xticks=(.1, 1, 10))
    ax.set_xticklabels(["0,1", "1", "10"])
    ax.yaxis.set_major_formatter(lambda v, _: coma(v))
    ax.legend(loc="lower right", handlelength=2.4)
    guardar(fig, "roc")


def margen_oclusion():
    """Figura central: EER contra margen, con y sin oclusión en train, con la cara libre y con 30 % tapado."""
    with open(AQUI / "datos/resultados.csv") as fh:
        R = {(f["modelo"], int(f["oclusion"])): f for f in csv.DictReader(fh)}
    if not all((k, 30) in R for k in ("m000", "occ_m000", "occ_m020", "occ_m035", "occ_mo")):
        return print("falta margen_oclusion: corridas sin terminar")
    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.1), gridspec_kw={"wspace": 0.38})
    ms = (0, .2, .35, .5)
    for ax, nivel, t in zip(axs, (0, 30), ("(a) Cara libre", "(b) 30 % tapado")):
        for pre, c, mk, lab in (("", NARANJA, "s", "Entrenada sin oclusión"), ("occ_", AZUL, "o", "Entrenada con oclusión")):
            f = [R[f"{pre}m0{int(100 * m):02d}", nivel] for m in ms]
            ax.errorbar(ms, [float(r["eer"]) for r in f], [float(r["eer_sd"]) for r in f], color=c, marker=mk, ms=4,
                        capsize=2, elinewidth=.8, label=lab)
        r = R["occ_mo", nivel]
        ax.errorbar([.66], [float(r["eer"])], [float(r["eer_sd"])], color=VIOLETA, marker="D", ms=4.5, capsize=2,
                    elinewidth=.8, ls="none", label="$m(o)$, con oclusión")
        ax.set_title(t, fontsize=8, pad=3)
        ax.set(xlim=(-.05, .74), xticks=(*ms, .66), xlabel="margen $m$ (rad)")
        ax.set_xticklabels(["0", "0,2", "0,35", "0,5", "$m(o)$"])
        ax.set_ylim(0, None)
    axs[0].set_ylabel("EER en LFW (%)")
    for ax in axs:
        ax.yaxis.set_major_formatter(lambda v, _: coma(v))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.1), fontsize=6.8, handlelength=1.4, columnspacing=.8)
    guardar(fig, "margen_oclusion")


def errores():
    """Pares del protocolo de LFW con el 30 % tapado, semilla 0, umbral de cada modelo fijado en CASIA validación.

    Pares elegidos a mano por el autor entre personas conocidas: (a) genuinos que solo acepta la red entrenada con
    oclusión; (b) genuinos que las dos redes aceptan con la cara libre y rechazan con el parche."""
    store = AQUI.parent.parent / "data/derived/lfw_eval.npz"
    if not store.exists():
        return print("falta errores: no está", store)
    z = {k: np.load(analisis.rutas(k, 30)[0]) for k in ("m050", "occ_m050")}
    libre = {k: np.load(analisis.rutas(k, 0)[0])["scores"] for k in z}
    tau = {k: json.loads((analisis.rutas(k, 0, "eval_val")[0].parent / "tau.json").read_text())["tau"] for k in z}
    s, y = {k: z[k]["scores"] for k in z}, z["m050"]["labels"].astype(bool)
    sin, con = s["m050"] >= tau["m050"], s["occ_m050"] >= tau["occ_m050"]
    a, b = [197, 3710], [1340, 3624]  # Kirchner, Aniston; Reeves, Spears
    assert all(y[i] and not sin[i] and con[i] for i in a), "un par de (a) no cumple su condición"
    assert all(y[i] and not sin[i] and not con[i] and all(libre[k][i] >= tau[k] for k in z) for i in b), "un par de (b) no cumple"
    elegidos = a + b
    fr, fa = np.flatnonzero(y & ~con), np.flatnonzero(~y & con)
    (AQUI / "datos/errores.json").write_text(json.dumps({  # conteos para el texto, semilla 0, 30 % tapado
        "genuinos": int(y.sum()), "impostores": int((~y).sum()), "resueltos": int((y & ~sin & con).sum()),
        "rechazos_sin": int((y & ~sin).sum()), "rechazos_con": len(fr), "aceptados_sin": int((~y & sin).sum()), "aceptados_con": len(fa)}))
    with np.load(store) as st:
        assert np.array_equal(st["keys"], z["m050"]["keys"]), "otro store de LFW"
        imgs = st["images"][..., ::-1]  # el store está en BGR
    keys, boxes = list(z["m050"]["keys"]), z["m050"]["boxes"]
    fig, axs = plt.subplots(1, 8, figsize=(DOBLE, 1.2), gridspec_kw={"wspace": .04})
    for j, i in enumerate(elegidos):
        a, b = keys.index(z["m050"]["left"][i]), keys.index(z["m050"]["right"][i])
        tapada = imgs[b].copy()
        yy, xx, h, w = boxes[b]
        tapada[yy:yy + h, xx:xx + w] = 127
        for ax, im in zip(axs[2 * j:2 * j + 2], (imgs[a], tapada)):
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        tipo = z["m050"]["left"][i].split("/")[0].replace("_", " ").replace("Nestor", "Néstor")
        axs[2 * j].text(1.02, -.1, f"{tipo}\nsin oclusión: {coma(s['m050'][i], 2)}  con: {coma(s['occ_m050'][i], 2)}",
                        transform=axs[2 * j].transAxes, ha="center", va="top", fontsize=6.8)
    fig.canvas.draw()
    for i, t in ((0, "(a) Resueltos al entrenar con oclusión"), (4, "(b) Errores que causa el parche")):
        izq, der = axs[i].get_position(), axs[i + 3].get_position()
        fig.text((izq.x0 + der.x1) / 2, izq.y1 + .04, t, ha="center", va="bottom", fontsize=8)
    guardar(fig, "errores")


if __name__ == "__main__":
    pipeline(); margen(); roc(); margen_oclusion(); errores()
