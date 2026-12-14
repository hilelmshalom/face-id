"""Tablas y números del paper en LaTeX, desde datos/ (salida de analisis.py). Lo que falta sale como [pendiente].

    .venv/bin/python paper/tablas.py

numeros.tex define \\dif{contraste}, \\eer{modelo}{nivel} y \\tar{modelo}{nivel} para usar en el texto.
"""
import csv
import json
from pathlib import Path

AQUI = Path(__file__).resolve().parent
R = {(f["modelo"], int(f["oclusion"])): f for f in csv.DictReader(open(AQUI / "datos/resultados.csv"))}
D = json.loads((AQUI / "datos/contrastes.json").read_text())
PEND = r"\textbf{[pend.]}"


def num(x, d=2):
    return f"{float(x):.{d}f}".replace("-", "$-$").replace(".", ",")


def celda(m, o, k="eer", d=2):
    f = R.get((m, o))
    if f is None:
        return PEND
    return num(f[k], d) + (f"$\\pm${num(f[k + '_sd'], d)}" if f[k + "_sd"] != "nan" else "")


def numeros():
    out = [r"% generado por tablas.py: no editar", r"\makeatletter",
           r"\newcommand{\dif}[1]{\@ifundefined{dif@#1}{\textbf{[pend.]}}{\@nameuse{dif@#1}}}",
           r"\newcommand{\eer}[2]{\@ifundefined{eer@#1@#2}{\textbf{[pend.]}}{\@nameuse{eer@#1@#2}}}",
           r"\newcommand{\tar}[2]{\@ifundefined{tar@#1@#2}{\textbf{[pend.]}}{\@nameuse{tar@#1@#2}}}"]
    for k, d in D.items():
        out.append(rf"\@namedef{{dif@{k}}}{{{num(d['delta_pp'])}~pp (IC95 [{num(d['lo95_pp'])};~{num(d['hi95_pp'])}])}}")
    for (m, o), f in R.items():
        out.append(rf"\@namedef{{eer@{m}@{o}}}{{{num(f['eer'])}}}\@namedef{{tar@{m}@{o}}}{{{num(f['tar3'], 1)}}}")
    (AQUI / "numeros.tex").write_text("\n".join(out + [r"\makeatother", ""]))


def tabla(nombre, columnas, filas):
    cuerpo = "\n".join(" & ".join(f) + r" \\" if isinstance(f, tuple) else f for f in filas)
    (AQUI / f"tab_{nombre}.tex").write_text(
        f"% generado por tablas.py: no editar\n\\begin{{tabular}}{{{columnas}}}\n\\toprule\n{cuerpo}\n\\bottomrule\n\\end{{tabular}}\n")


def main():
    numeros()
    fila = lambda t, m: (t, celda(m, 0), celda(m, 0, "tar3"), celda(m, 0, "acc"))
    tabla("perdidas", "@{}lccc@{}", [("Pérdida", "EER", r"TAR@FAR=$10^{-3}$", "Accuracy"), r"\midrule",
          fila("Triplet", "triplet"), fila("Softmax", "softmax"), r"\midrule",
          fila(r"ArcFace, $m=0$", "m000"), fila(r"ArcFace, $m=0{,}2$", "m020"), fila(r"ArcFace, $m=0{,}35$", "m035"),
          fila(r"ArcFace, $m=0{,}5$", "m050"), r"\midrule",
          fila("CosFace", "cosface"), fila("AdaFace", "adaface"), fila("MagFace", "magface")])
    o = lambda t, m: (t, celda(m, 0), celda(m, 30), celda(m, 30, "tar3", 1))
    tabla("oclusion", "@{}lccc@{}", [("", "Libre", r"\multicolumn{2}{c@{}}{30 \% tapado}"),
          r"\cmidrule(lr){2-2}\cmidrule(l){3-4}", ("Modelo", "EER", "EER", "TAR"), r"\midrule",
          r"\multicolumn{4}{@{}l}{\emph{Entrenada sin oclusión}} \\",
          *[o(rf"$m={t}$", m) for t, m in (("0", "m000"), ("0{,}2", "m020"), ("0{,}35", "m035"), ("0{,}5", "m050"))], r"\midrule",
          r"\multicolumn{4}{@{}l}{\emph{Entrenada con oclusión}} \\",
          *[o(rf"$m={t}$", m) for t, m in (("0", "occ_m000"), ("0{,}2", "occ_m020"), ("0{,}35", "occ_m035"), ("0{,}5", "occ_m050"))],
          o(r"$m(o)$ (propia)", "occ_mo")])
    tabla("ejes", "@{}lrcc@{}", [("Red (ArcFace, $m=0{,}5$)", "Par. (M)", "Libre", r"30 \% tapado"), r"\midrule",
          *[(t, p, celda(m, 0), celda(m, 30)) for t, p, m in (("CNN de 4 capas", "0,5", "cnn4"), ("MobileFaceNet", "2,1", "m050"),
            ("IResNet-18", "24,0", "r18"), ("IResNet-34", "34,1", "r34"), ("IResNet-50", "43,6", "r50"), (r"ConvNeXt-T, $7\times7$ $^{*}$", "28,2", "cx"),
            (r"ConvNeXt-T modif., $3\times3$ $^{*}$", "46,9", "cx_k3"), (r"ConvNeXt-T modif., $5\times5$ $^{*}$", "47,0", "cx_k5"))], r"\midrule",
          r"\multicolumn{4}{@{}l}{\emph{Entrenadas con oclusión}} \\",
          *[(t, p, celda(m, 0), celda(m, 30)) for t, p, m in (("MobileFaceNet (A)", "2,1", "occ_m050"), ("B: autoatención", "2,6", "occ_b"),
            ("C: máscara auxiliar", "2,1", "occ_c"), ("D: máscara activa", "2,1", "occ_d"), ("IResNet-18", "24,0", "occ_r18"),
            ("IResNet-50", "43,6", "occ_r50"))]])


if __name__ == "__main__":
    main()
