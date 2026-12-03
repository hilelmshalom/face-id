"""Un único preprocesado para test y demo: foto -> crop 112×112 alineado -> entrada de la red.

CASIA ya viene alineado: en train se usa solo to_input. LFW, webcam y demo pasan por preprocess y to_input.
"""

import cv2
import numpy as np

from faceid.align import ARCFACE_TEMPLATE_112, align_face, nme, roll, yaw_proxy

# [E] Si no hay cara: suponemos que ocupa el cuadrado central de lado 0,5 × min(alto, ancho).
# En LFW (250×250, caras centradas por construcción) los ojos quedan así cerca de la plantilla.
FALLBACK_SIDE = 0.5


def _fallback_points(shape):
    """La plantilla escalada al cuadrado central: alinear con estos puntos es un recorte central."""
    h, w = shape[:2]
    side = FALLBACK_SIDE * min(h, w)
    return ARCFACE_TEMPLATE_112 * side / 112 + [(w - side) / 2, (h - side) / 2]


def central_face(faces, width, height):
    """Índice de la cara cuya caja tiene el centro más cerca del centro de la imagen."""
    centers = (faces.boxes[:, :2] + faces.boxes[:, 2:]) / 2
    return int(np.argmin(np.linalg.norm(centers - [width / 2, height / 2], axis=1)))


def pad_to_square(img):
    """Lienzo cuadrado con margen negro y la imagen centrada (SCRFD y los giros necesitan margen)."""
    alto, ancho = img.shape[:2]
    lado = int(np.ceil(np.hypot(alto, ancho)))
    arriba, izq = (lado - alto) // 2, (lado - ancho) // 2
    canvas = np.zeros((lado, lado, 3), img.dtype)
    canvas[arriba:arriba + alto, izq:izq + ancho] = img
    return canvas


def measure_crop(crop_bgr, detector, threshold=0.5):
    """Mide qué tan alineado viene un crop ya alineado (CASIA): detecta con margen y compara con la plantilla.

    Devuelve n_faces, score, points (5×2 en coordenadas del crop, lista plana), nme, yaw y roll.
    """
    canvas = pad_to_square(crop_bgr)
    offset = (canvas.shape[0] - crop_bgr.shape[0]) // 2  # el crop queda centrado en el lienzo
    faces = detector.detect(canvas, threshold)
    row = {"n_faces": len(faces), "score": np.nan, "points": None, "nme": np.nan, "yaw": np.nan, "roll": np.nan}
    if len(faces):
        i = central_face(faces, *canvas.shape[1::-1])
        pts = faces.points[i] - offset
        row.update(score=float(faces.scores[i]), points=pts.ravel().tolist(), nme=nme(pts),
                   yaw=yaw_proxy(pts), roll=roll(pts))
    return row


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
    i = central_face(faces, *img_bgr.shape[1::-1])
    pts = faces.points[i]
    info = {"status": status, "n_faces": len(faces), "score": float(faces.scores[i]), "points": pts,
            "yaw": yaw_proxy(pts), "roll": roll(pts)}
    return cv2.cvtColor(align_face(img_bgr, pts), cv2.COLOR_BGR2RGB), info


def to_input(crop_rgb):
    """Crop(s) RGB uint8 (…, 112, 112, 3) -> float32 (…, 3, 112, 112) en [-1, 1], como espera w600k_r50."""
    x = (np.asarray(crop_rgb, np.float32) / 255 - 0.5) / 0.5
    return np.moveaxis(x, -1, -3)
