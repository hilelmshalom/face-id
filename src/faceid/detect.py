"""Detección de caras con SCRFD (det_10g.onnx de buffalo_l) y un formato común para cualquier detector."""

from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Faces:
    """Caras detectadas en una imagen, en píxeles de esa imagen.

    boxes: (N, 4) x1, y1, x2, y2 · points: (N, 5, 2) en el orden de ARCFACE_TEMPLATE_112 · scores: (N,)
    """

    boxes: np.ndarray
    points: np.ndarray
    scores: np.ndarray

    def __len__(self):
        return len(self.scores)


def yunet_faces(raw) -> Faces:
    """Salida de cv2.FaceDetectorYN.detect (filas x, y, w, h, 10 coords, score) -> Faces."""
    if raw is None:
        return Faces(np.zeros((0, 4), np.float32), np.zeros((0, 5, 2), np.float32), np.zeros(0, np.float32))
    boxes = np.column_stack([raw[:, 0], raw[:, 1], raw[:, 0] + raw[:, 2], raw[:, 1] + raw[:, 3]])
    return Faces(boxes, raw[:, 4:14].reshape(-1, 5, 2), raw[:, 14])


class SCRFD:
    """SCRFD de insightface: 3 strides (8, 16, 32), 2 anclas por posición, salida sin dimensión de batch."""

    strides = (8, 16, 32)
    anchors_per_cell = 2

    def __init__(self, model_path, nms_threshold=0.4, providers=("CPUExecutionProvider",)):
        """providers: en orden de preferencia, p. ej. ("CUDAExecutionProvider", "CPUExecutionProvider")."""
        if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # carga las libs CUDA instaladas con pip (onnxruntime-gpu[cuda,cudnn])
        self.session = ort.InferenceSession(str(model_path), providers=list(providers))
        self.provider = self.session.get_providers()[0]
        if self.provider != providers[0]:  # onnxruntime cae a CPU en silencio si no puede cargar CUDA
            raise RuntimeError(f"se pidió {providers[0]} pero la sesión usa {self.provider}")
        self.input_name = self.session.get_inputs()[0].name
        self.nms_threshold = nms_threshold
        self._centers = {}

    def _anchor_centers(self, size, stride):
        """Centro (x, y) de cada ancla del mapa de un stride, repetido por cada ancla de la celda."""
        key = (size, stride)
        if key not in self._centers:
            cells = size // stride
            ys, xs = np.mgrid[:cells, :cells]
            centers = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            self._centers[key] = np.repeat(centers, self.anchors_per_cell, axis=0)
        return self._centers[key]

    def detect(self, img_bgr, threshold=0.5, input_size=640) -> Faces:
        # letterbox: escala para entrar en input_size × input_size y pega arriba a la izquierda (como insightface)
        h, w = img_bgr.shape[:2]
        scale = input_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        canvas = np.zeros((input_size, input_size, 3), np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(img_bgr, (new_w, new_h))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (input_size, input_size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(None, {self.input_name: blob})

        boxes, points, scores = [], [], []
        n = len(self.strides)
        for i, stride in enumerate(self.strides):
            s = outs[i][:, 0]
            keep = s >= threshold
            centers = self._anchor_centers(input_size, stride)[keep]
            d_box = outs[i + n][keep] * stride
            d_pts = outs[i + 2 * n][keep].reshape(-1, 5, 2) * stride
            boxes.append(np.hstack([centers - d_box[:, :2], centers + d_box[:, 2:]]))
            points.append(centers[:, None, :] + d_pts)
            scores.append(s[keep])
        boxes = np.concatenate(boxes) / scale
        points = np.concatenate(points) / scale
        scores = np.concatenate(scores)

        xywh = np.column_stack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
        keep = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), threshold, self.nms_threshold),
                        dtype=int).reshape(-1)
        keep = keep[np.argsort(-scores[keep])]  # de mayor a menor puntaje
        return Faces(boxes[keep].astype(np.float32), points[keep].astype(np.float32), scores[keep])
