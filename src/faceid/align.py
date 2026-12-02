"""Alineación facial: plantilla ArcFace, similitud por mínimos cuadrados y medidas sobre los 5 puntos.

Los 5 puntos van en el orden de la plantilla: ojo izq., ojo der., nariz, comisura izq., comisura der.
("izq." = lado izquierdo de la imagen).
"""

import cv2
import numpy as np

# Posición canónica de 5 landmarks en un crop 112×112 (insightface, utils/face_align.py: arcface_dst).
ARCFACE_TEMPLATE_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def estimate_similarity(src, dst=ARCFACE_TEMPLATE_112):
    """Matriz 2×3 de la similitud (escala, giro y traslación) que mejor lleva src a dst.

    Mínimos cuadrados con solución cerrada (Umeyama, 1991): lo mismo que hace norm_crop de insightface.
    """
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    src_c, dst_c = src - src.mean(0), dst - dst.mean(0)
    u, sv, vt = np.linalg.svd(dst_c.T @ src_c / len(src))
    d = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])  # fuerza una rotación, nunca un espejo
    rot = u @ d @ vt
    scale = np.trace(np.diag(sv) @ d) / src_c.var(0).sum()
    shift = dst.mean(0) - scale * rot @ src.mean(0)
    return np.hstack([scale * rot, shift[:, None]]).astype(np.float32)


def align_face(img, points):
    """Crop 112×112 con los 5 puntos llevados lo más cerca posible de la plantilla."""
    return cv2.warpAffine(img, estimate_similarity(points), (112, 112), borderValue=0)


def _eyes(points):
    p = np.asarray(points, np.float64)
    return p, p[1] - p[0]


def nme(points, ref=ARCFACE_TEMPLATE_112):
    """Error medio entre points y ref, dividido por la distancia entre los ojos de ref."""
    ref = np.asarray(ref, np.float64)
    return float(np.linalg.norm(np.asarray(points) - ref, axis=1).mean() / np.linalg.norm(ref[1] - ref[0]))


def yaw_proxy(points):
    """Corrimiento de la nariz sobre la línea de ojos, en distancias entre ojos.

    0 = frontal; ±0,5 = la nariz a la altura de un ojo. Positivo: hacia el ojo derecho de la imagen.
    En perfiles marcados supera 1, porque los ojos quedan casi juntos y la distancia que divide se achica.
    No depende del giro en el plano, porque se mide a lo largo de la línea de ojos.
    """
    p, axis = _eyes(points)
    return float(np.dot(p[2] - (p[0] + p[1]) / 2, axis) / np.dot(axis, axis))


def roll(points):
    """Ángulo de la línea de ojos en grados, antihorario (en la imagen, y crece hacia abajo)."""
    _, (dx, dy) = _eyes(points)
    return float(np.degrees(np.arctan2(-dy, dx)))
