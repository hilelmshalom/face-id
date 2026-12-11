"""Colores y estilo Watch Wizards para las figuras del póster (misma fuente que el design system).

    from faceid import ww_theme as ww
    ww.use()
    ax.hist(gen, color=ww.COLORS["genuine"]); ax.hist(imp, color=ww.COLORS["impostor"])
    ww.save(fig, "figs/histogramas.pdf")
"""

from pathlib import Path

import matplotlib.pyplot as plt

STYLE = Path(__file__).with_name("watch_wizards.mplstyle")

# Mapa semántico fijo (valores del tema Impresión, el del póster):
# el ámbar es solo impostor o riesgo; los resultados de ArcFace van en violeta.
COLORS = {
    "canvas": "#1A1436", "card": "#2A2052", "border": "#4B3787",
    "ink": "#F8FAFC", "muted": "#BEB4D8",
    "genuine": "#22D3EE", "positive": "#22D3EE",
    "impostor": "#FBBF24", "negative": "#FBBF24",
    "anchor": "#F8FAFC",
    "arcface": "#C084FC", "arcface_fill": "#A855F7",
    "softmax": "#818CF8", "triplet": "#9A8FBC", "baseline": "#66598E",
}


def use():
    """Aplica el estilo a todo lo que se dibuje después (Matplotlib y Seaborn)."""
    plt.style.use(STYLE)


def save(fig, path, transparent=True):
    """Guarda a 300 dpi. Usar .pdf o .svg para imprimir; transparent=True deja ver la tarjeta del póster."""
    fig.savefig(path, transparent=transparent)
