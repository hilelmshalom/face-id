# /// script
# requires-python = ">=3.12"
# dependencies = ["opencv-python>=4.8,<6"]
# ///
"""Vista local de YuNet. Desde PowerShell: uv run --script scripts/webcam_yunet.py"""

import argparse
import os
import sys
from pathlib import Path

import cv2

MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
MODEL = Path(os.environ.get("FACEID_DATA", ".")) / "models/face_detection_yunet_2023mar.onnx"
WINDOW = "YuNet - ojos en vivo (Esc para salir)"


def dibujar_detecciones(frame, caras):
    """Superpone la caja y la línea entre los dos ojos en el fotograma original."""
    if caras is None:
        return
    for cara in caras:
        x, y, ancho, alto = cara[:4].round().astype(int)
        ojos = cara[4:8].reshape(2, 2).round().astype(int)
        cv2.rectangle(frame, (x, y), (x + ancho, y + alto), (0, 210, 255), 1)
        cv2.line(frame, ojos[0], ojos[1], (0, 210, 255), 1, cv2.LINE_AA)
        for ojo in ojos:
            cv2.drawMarker(frame, ojo, (0, 0, 255), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camara", type=int, default=0, help="Índice de la cámara (por defecto 0)")
    parser.add_argument("--modelo", type=Path, default=MODEL, help="Ruta al ONNX de YuNet")
    args = parser.parse_args()
    if not args.modelo.is_file():
        parser.exit(1, f"No se encontró el modelo: {args.modelo}\nBajalo de {MODEL_URL} y usá --modelo o definí FACEID_DATA.\n")

    detector = cv2.FaceDetectorYN.create(str(args.modelo), "", (112, 112))
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    captura = cv2.VideoCapture(args.camara, backend)
    try:
        if not captura.isOpened():
            parser.exit(1, f"No se pudo abrir la cámara {args.camara}.\n")
        while True:
            ok, frame = captura.read()
            if not ok:
                parser.exit(1, "La cámara no entregó un fotograma.\n")
            alto, ancho = frame.shape[:2]
            detector.setInputSize((ancho, alto))
            _, caras = detector.detect(frame)
            dibujar_detecciones(frame, caras)
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        captura.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
