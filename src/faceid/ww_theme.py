"""Colores y estilo Watch Wizards para las figuras del póster (misma fuente que el design system).

    from faceid import ww_theme as ww
    ww.use()            # tema Impresión (oscuro); ww.use("claro") para fondo blanco
    ax.hist(gen, color=ww.COLORS["genuine"]); ax.hist(imp, color=ww.COLORS["impostor"])
    ww.save(fig, "figs/histogramas.pdf")
"""

from pathlib import Path

import matplotlib.pyplot as plt

STYLES = {
    "impresion": Path(__file__).with_name("watch_wizards.mplstyle"),
    "claro": Path(__file__).with_name("watch_wizards_claro.mplstyle"),
}
STYLE = STYLES["impresion"]

# Mapa semántico fijo, igual en los dos temas:
# el ámbar es solo impostor o riesgo; los resultados de ArcFace van en violeta.
THEMES = {
    "impresion": {
        "canvas": "#1A1436", "card": "#2A2052", "border": "#4B3787",
        "ink": "#F8FAFC", "muted": "#BEB4D8",
        "genuine": "#22D3EE", "positive": "#22D3EE",
        "impostor": "#FBBF24", "negative": "#FBBF24",
        "anchor": "#F8FAFC",
        "arcface": "#C084FC", "arcface_fill": "#A855F7",
        "softmax": "#818CF8", "triplet": "#9A8FBC", "baseline": "#66598E",
    },
    # Claro: tonos oscurecidos para que el texto llegue a 4,5:1 sobre blanco.
    # impostor (#EA580C) es para barras y áreas; impostor_text (#C2410C) para rótulos.
    "claro": {
        "canvas": "#F8F7FC", "card": "#FFFFFF", "border": "#E2E0EC",
        "ink": "#1E1340", "muted": "#6E6592",
        "genuine": "#0369A1", "positive": "#0369A1",
        "impostor": "#EA580C", "negative": "#EA580C", "impostor_text": "#C2410C",
        "anchor": "#1E1340",
        "arcface": "#5B21B6", "arcface_fill": "#8B5CF6",
        "softmax": "#7C73A0", "triplet": "#A39DC0", "baseline": "#C9C5DB",
    },
}
COLORS = dict(THEMES["impresion"])


def use(theme="impresion"):
    """Aplica el estilo a todo lo que se dibuje después (Matplotlib y Seaborn) y deja COLORS en ese tema."""
    plt.style.use(STYLES[theme])
    COLORS.clear()
    COLORS.update(THEMES[theme])  # en el lugar: quien ya importó COLORS ve el tema nuevo


def save(fig, path, transparent=True):
    """Guarda a 300 dpi. Usar .pdf o .svg para imprimir; transparent=True deja ver la tarjeta del póster."""
    fig.savefig(path, transparent=transparent)
