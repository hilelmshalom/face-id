"""Un único preprocesado para test y demo: foto -> crop 112×112 alineado -> entrada de la red.

CASIA ya viene alineado: en train se usa solo to_input. LFW, webcam y demo pasan por preprocess y to_input.
"""

import cv2
import numpy as np

from faceid.align import ARCFACE_TEMPLATE_112, align_face, roll, yaw_proxy

# [E] Si no hay cara: suponemos que ocupa el cuadrado central de lado 0,5 × min(alto, ancho).
# En LFW (250×250, caras centradas por construcción) los ojos quedan así cerca de la plantilla.
FALLBACK_SIDE = 0.5


def _fallback_points(shape):
    """La plantilla escalada al cuadrado central: alinear con estos puntos es un recorte central."""
    h, w = shape[:2]
    side = FALLBACK_SIDE * min(h, w)
    return ARCFACE_TEMPLATE_112 * side / 112 + [(w - side) / 2, (h - side) / 2]


def preprocess(img_bgr, detector, threshold=0.5, retry_threshold=0.2):
    """Detecta, elige una cara y alinea. Devuelve (crop RGB uint8 112×112, info).

    Política: varias caras -> la más cercana al centro ("multi"); ninguna -> reintento con umbral bajo
    ("retry"); sigue sin haber -> recorte central ("fallback"). Nunca descarta la foto.
    info: status, n_faces, score, points (5×2 en la foto, None en fallback), yaw y roll.
    """
    status, faces = "ok", detector.detect(img_bgr, threshold)
    if len(faces) == 0:
        status, faces = "retry", detector.detect(img_bgr, retry_threshold)
    if len(faces) == 0:
        crop = align_face(img_bgr, _fallback_points(img_bgr.shape))
        info = {"status": "fallback", "n_faces": 0, "score": np.nan, "points": None, "yaw": np.nan, "roll": np.nan}
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), info
    if len(faces) > 1 and status == "ok":
        status = "multi"
    h, w = img_bgr.shape[:2]
    centers = (faces.boxes[:, :2] + faces.boxes[:, 2:]) / 2
    i = int(np.argmin(np.linalg.norm(centers - [w / 2, h / 2], axis=1)))
    pts = faces.points[i]
    info = {"status": status, "n_faces": len(faces), "score": float(faces.scores[i]), "points": pts,
            "yaw": yaw_proxy(pts), "roll": roll(pts)}
    return cv2.cvtColor(align_face(img_bgr, pts), cv2.COLOR_BGR2RGB), info


def to_input(crop_rgb):
    """Crop(s) RGB uint8 (…, 112, 112, 3) -> float32 (…, 3, 112, 112) en [-1, 1], como espera w600k_r50."""
    x = (np.asarray(crop_rgb, np.float32) / 255 - 0.5) / 0.5
    return np.moveaxis(x, -1, -3)
