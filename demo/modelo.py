"""Inferencia local con el checkpoint de la muestra y el pipeline del entrenamiento."""

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from faceid.detect import SCRFD
from faceid.train.align import norm_crop
from faceid.train.engine import embed
from faceid.train.models import load_backbone
from faceid.train.verification import l2n

RUN = "mbf-arcface-afin-s0"
CHECKPOINT_HASH = "c03a6a11f6910977b698d5c437ae02e67aa9aa16c5b892e8307dbeddc4f00a77"
PESOS = {
    RUN: CHECKPOINT_HASH,
    "mbf-triplet-afin-s0": "20a896e32a885150bb82dd4c0e82265159ef5d806aae9671028a6d864f141dac",
}
DETECTOR_HASH = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"
CAPACIDAD = 50


def datos_locales():
    habitual = r"D:\dataset-faceid" if os.name == "nt" else "/mnt/d/dataset-faceid"
    return Path(os.environ.get("FACEID_DATA", habitual))


def verificar_archivo(path, esperado):
    with path.open("rb") as archivo:
        if hashlib.file_digest(archivo, "sha256").hexdigest() != esperado:
            raise ValueError(
                f"El archivo no coincide con el usado en validación: {path}"
            )


class Modelo:
    def __init__(self, datos, run=RUN, detector_compartido=None):
        ckpt = datos / "models" / "face-recognition" / run / "best.pt"
        detector = datos / "models/buffalo_l/det_10g.onnx"
        verificar_archivo(ckpt, PESOS[run])
        verificar_archivo(detector, DETECTOR_HASH)
        os.environ.setdefault(
            "FR_ARCFACE_TORCH", str(datos / "insightface/recognition/arcface_torch")
        )
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.red, _ = load_backbone(ckpt)
        ort.disable_telemetry_events()
        ort.set_default_logger_severity(
            3
        )  # El ONNX declara salidas a 640 y el train usó 320.
        self.detector = detector_compartido or SCRFD(detector)

    def caras(self, imagen):
        return self.detector.detect(imagen, threshold=0.3, input_size=320)

    def vectores(self, imagen, puntos):
        crops = [
            cv2.cvtColor(norm_crop(imagen, p, 112), cv2.COLOR_BGR2RGB) for p in puntos
        ]
        return l2n(embed(self.red, np.stack(crops), torch.device("cpu")))
