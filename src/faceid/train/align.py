"""[faceid.train.align] Copia versionada de `align.py` (skill face-recognition-training, probada con --selftest).
Se edita acá, no en la skill. Selftest: `python -m faceid.train.align --selftest`.

Alineación de caras a la plantilla canónica de ArcFace (5 puntos -> 112x112).

Uso típico (la MISMA función en train, test y demo):

    from align import norm_crop
    crop = norm_crop(img_bgr, kps)          # kps: (5, 2) en píxeles de img
    # orden de kps: ojo izq. de la IMAGEN, ojo der. de la IMAGEN, nariz,
    #               comisura izq. de la IMAGEN, comisura der. de la IMAGEN

Notas
- La transformación es de SIMILITUD (rotación + escala uniforme + traslación,
  4 grados de libertad), que es lo que InsightFace llama "affine" en
  `norm_crop`. No usar una afín completa de 6 DoF: deforma la cara.
- "izquierdo" = lado izquierdo de la imagen (el ojo DERECHO del sujeto).
  RetinaFace/InsightFace ya devuelven los 5 puntos en este orden.
  MediaPipe usa nombres del punto de vista del sujeto: hay que reordenar
  (ver `mediapipe_facemesh_to_5pts`).
- `bbox_crop` es el baseline "sin alinear" de la ablación H5 (recorte centrado
  de la bbox, cuadrado, reescalado a 112x112).

Test mínimo:  python -m faceid.train.align --selftest
"""
from __future__ import annotations

import argparse

import numpy as np

# Plantilla de 5 puntos de ArcFace / InsightFace para 112x112 (x, y).
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],  # ojo izquierdo de la imagen
        [73.5318, 51.5014],  # ojo derecho de la imagen
        [56.0252, 71.7366],  # punta de la nariz
        [41.5493, 92.3655],  # comisura izquierda de la imagen
        [70.7299, 92.2041],  # comisura derecha de la imagen
    ],
    dtype=np.float32,
)


def template_for_size(image_size: int = 112) -> np.ndarray:
    """Escala la plantilla como InsightFace: múltiplos de 112 o de 128 (+8 px en x)."""
    if image_size % 112 == 0:
        ratio, diff_x = image_size / 112.0, 0.0
    elif image_size % 128 == 0:
        ratio = image_size / 128.0
        diff_x = 8.0 * ratio
    else:
        raise ValueError("image_size debe ser múltiplo de 112 o de 128")
    dst = ARCFACE_TEMPLATE_112 * ratio
    dst[:, 0] += diff_x
    return dst.astype(np.float32)


def estimate_norm(kps: np.ndarray, image_size: int = 112, backend: str = "skimage") -> np.ndarray:
    """Matriz 2x3 de similitud que lleva `kps` (5x2) a la plantilla.

    backend="skimage": mínimos cuadrados (Umeyama), igual que InsightFace.
    backend="cv2":     cv2.estimateAffinePartial2D con LMEDS (robusto, 4 DoF).
    """
    src = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    dst = template_for_size(image_size)
    if backend == "skimage":
        from skimage.transform import SimilarityTransform

        if hasattr(SimilarityTransform, "from_estimate"):  # skimage >= 0.26
            tform = SimilarityTransform.from_estimate(src, dst)
        else:
            tform = SimilarityTransform()
            tform.estimate(src, dst)
        M = np.asarray(tform.params[0:2, :], dtype=np.float64)
    elif backend == "cv2":
        import cv2

        M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if M is None:
            raise RuntimeError("cv2.estimateAffinePartial2D no convergió")
    else:
        raise ValueError(f"backend desconocido: {backend}")
    return M


def norm_crop(img: np.ndarray, kps: np.ndarray, image_size: int = 112, backend: str = "skimage") -> np.ndarray:
    """Recorte alineado image_size x image_size (mismo dtype y canales que `img`)."""
    import cv2

    M = estimate_norm(kps, image_size, backend)
    return cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)


def transform_points(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return pts @ M[:, :2].T + M[:, 2]


def bbox_crop(img: np.ndarray, bbox, image_size: int = 112, scale: float = 1.0) -> np.ndarray:
    """Baseline sin alinear (H5): recorte cuadrado centrado en la bbox -> image_size."""
    import cv2

    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * scale
    s = image_size / side
    M = np.array([[s, 0, image_size / 2 - s * cx], [0, s, image_size / 2 - s * cy]], dtype=np.float64)
    return cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)


# Índices de MediaPipe FaceMesh / FaceLandmarker (478 puntos) para armar 5 puntos.
# [C] conocimiento previo: verificalos dibujándolos sobre 2-3 imágenes antes de usarlos.
MP_RIGHT_EYE = (33, 133)   # ojo derecho del SUJETO = izquierdo de la imagen
MP_LEFT_EYE = (362, 263)   # ojo izquierdo del SUJETO = derecho de la imagen
MP_NOSE_TIP = 1
MP_MOUTH_RIGHT = 61        # comisura derecha del sujeto = izquierda de la imagen
MP_MOUTH_LEFT = 291


def mediapipe_facemesh_to_5pts(landmarks_xy: np.ndarray) -> np.ndarray:
    """(478|468, 2) en píxeles -> (5, 2) en el orden de la plantilla ArcFace.

    El detector corto de MediaPipe (BlazeFace) da 6 keypoints con el CENTRO de la
    boca, no las comisuras: no sirve directo para esta plantilla. Usar FaceMesh.
    """
    L = np.asarray(landmarks_xy, dtype=np.float32)
    pts = np.stack(
        [
            L[list(MP_RIGHT_EYE)].mean(0),
            L[list(MP_LEFT_EYE)].mean(0),
            L[MP_NOSE_TIP],
            L[MP_MOUTH_RIGHT],
            L[MP_MOUTH_LEFT],
        ]
    )
    if pts[0, 0] > pts[1, 0]:
        raise ValueError("ojos invertidos: revisá índices u orden (¿imagen espejada?)")
    return pts


# ----------------------------------------------------------------------------- tests
def _synthetic_case(rng: np.random.Generator, H: int = 400, W: int = 360):
    """Imagen con 5 puntos dibujados, a partir de una similitud aleatoria conocida."""
    import cv2

    while True:  # sortear hasta que los 5 puntos caigan dentro de la imagen
        ang = np.deg2rad(rng.uniform(-30, 30))
        sc = rng.uniform(1.2, 2.5)
        R = sc * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        t = np.array([rng.uniform(0, W - 150), rng.uniform(0, H - 150)])
        kps = ARCFACE_TEMPLATE_112 @ R.T + t
        if (kps.min() > 10) and (kps[:, 0].max() < W - 10) and (kps[:, 1].max() < H - 10):
            break
    img = np.zeros((H, W, 3), np.uint8)
    for k, (x, y) in enumerate(kps):
        cv2.circle(img, (int(round(x)), int(round(y))), 3, (255, 255 - 40 * k, 40 * k), -1)
    return img, kps.astype(np.float32)


def selftest(n: int = 20, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for i in range(n):
        img, kps = _synthetic_case(rng)
        noisy = kps + rng.normal(0, 0.5, kps.shape).astype(np.float32)
        for backend in ("skimage", "cv2"):
            M = estimate_norm(kps, 112, backend)
            err = np.abs(transform_points(M, kps) - ARCFACE_TEMPLATE_112).max()
            assert err < 1e-2, (backend, i, err)
            # con ruido de 0.5 px el error en la plantilla tiene que ser chico
            Mn = estimate_norm(noisy, 112, backend)
            errn = np.linalg.norm(transform_points(Mn, kps) - ARCFACE_TEMPLATE_112, axis=1).max()
            assert errn < 1.5, (backend, i, errn)
        crop = norm_crop(img, kps)
        assert crop.shape == (112, 112, 3) and crop.dtype == np.uint8
        # el centro de masa de cada punto dibujado cae cerca de la plantilla
        mask = crop.max(axis=2) > 0
        ys, xs = np.nonzero(mask)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        d = np.linalg.norm(pts[:, None, :] - ARCFACE_TEMPLATE_112[None], axis=2)
        assign = d.argmin(1)
        for k in range(5):
            c = pts[assign == k].mean(0)
            assert np.linalg.norm(c - ARCFACE_TEMPLATE_112[k]) < 1.5, (i, k, c)
    # 128x128 (variante de InsightFace con offset en x)
    M = estimate_norm(ARCFACE_TEMPLATE_112 * 2, 128)
    assert np.allclose(transform_points(M, ARCFACE_TEMPLATE_112 * 2), template_for_size(128), atol=1e-2)
    # bbox_crop produce 112x112
    img, kps = _synthetic_case(rng)
    assert bbox_crop(img, (50, 60, 250, 300)).shape == (112, 112, 3)
    # MediaPipe: armado de 5 puntos con landmarks sintéticos
    L = np.zeros((478, 2), np.float32)
    L[list(MP_RIGHT_EYE)] = [[30, 50], [46, 52]]
    L[list(MP_LEFT_EYE)] = [[66, 52], [80, 50]]
    L[MP_NOSE_TIP] = [56, 72]
    L[MP_MOUTH_RIGHT] = [41, 92]
    L[MP_MOUTH_LEFT] = [71, 92]
    p5 = mediapipe_facemesh_to_5pts(L)
    assert p5.shape == (5, 2) and p5[0, 0] < p5[1, 0]
    print(f"align selftest OK ({n} casos sintéticos x 2 backends)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    selftest()
