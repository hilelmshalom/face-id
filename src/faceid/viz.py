"""Gráficos agnósticos al dataset: reciben datos ya cargados, no saben de carpetas ni parquet."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


def plot_samples_per_identity(counts: dict[str, pd.Series], title: str = "", clip: int = 20,
                              bins=None, ax=None):
    """Histograma de identidades según cuántas imágenes tienen.

    counts: {nombre: Serie identidad -> nº de imágenes}. Varias series se superponen semitransparentes.
    Valores >= clip caen en el último bin ("clip+"). bins por defecto: un bin por entero 1..clip.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))
    if bins is None:
        bins = np.arange(0.5, clip + 1.5)
    single = len(counts) == 1
    colors = ["C0"] if single else plt.cm.viridis(np.linspace(0, 0.9, len(counts)))
    for color, (name, c) in zip(colors, counts.items()):
        x = c.clip(upper=clip)
        if single:
            ax.hist(x, bins=bins, color=color, label=name)
        else:  # relleno casi transparente + contorno: las zonas donde coinciden se ven más oscuras
            ax.hist(x, bins=bins, color=color, alpha=0.08, histtype="stepfilled")
            ax.hist(x, bins=bins, color=color, alpha=0.9, histtype="step", label=name)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # ticks en enteros: son conteos
    ax.set(xlabel=f"imágenes por identidad (último bin = {clip}+)", ylabel="nº de identidades (log)",
           title=title)
    if len(counts) > 1:
        ax.legend(fontsize=7, ncol=min(len(counts), 5))
    return ax


LANDMARK_COLORS = ["red", "red", "lime", "cyan", "cyan"]  # ojos, nariz, boca


def plot_landmarks(ax, landmarks, size: int = 18):
    """Dibuja 5 landmarks (array 5×2, en píxeles de la imagen) sobre un eje."""
    pts = np.asarray(landmarks)
    ax.scatter(pts[:, 0], pts[:, 1], c=LANDMARK_COLORS, s=size, marker="+", linewidths=1.2)


def plot_face_grid(images: list, titles: list[str], h: int, w: int, suptitle: str = "",
                   landmarks=None, detections=None):
    """Grilla h×w de imágenes (PIL o arrays) con un título corto cada una.

    landmarks: array 5×2 opcional, se dibuja igual sobre todas (p. ej. una plantilla).
    detections: una entrada por imagen, en el mismo orden. Cada entrada es la matriz
        de caras devuelta por YuNet (una fila por cara), o None si no detectó caras.
    """
    assert len(images) == len(titles) == h * w, f"se esperaban {h * w} imágenes y títulos"
    if detections is not None and len(detections) != len(images):
        raise ValueError("Se espera una entrada de detecciones por imagen")
    fig, axes = plt.subplots(h, w, figsize=(1.5 * w, 1.7 * h), squeeze=False)
    for i, (ax, im, t) in enumerate(zip(axes.flat, images, titles)):
        ax.imshow(im)
        if landmarks is not None:
            plot_landmarks(ax, landmarks)
        if detections is not None and detections[i] is not None:
            for face in detections[i]:
                x, y, width, height = face[:4]
                ax.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor="gold"))
                plot_landmarks(ax, face[4:14].reshape(5, 2))
        ax.set_title(t, fontsize=7)
        ax.axis("off")
    fig.suptitle(suptitle)
    return fig
