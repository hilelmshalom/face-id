"""Ejecuta YuNet en un proceso por versión. Ver el control del notebook 02."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    detector = cv2.FaceDetectorYN.create(str(args.model), "", (112, 112))
    assert np.isclose(detector.getScoreThreshold(), 0.9)
    results = {"version": np.array(cv2.__version__)}
    with np.load(args.inputs) as data:
        for key in data.files:
            images = data[key]
            detector.setInputSize(images.shape[2:0:-1])
            for threshold in (0.9, 0.75, 0.5):
                detector.setScoreThreshold(threshold)
                counts = []
                # Guardar la fila cruda solo cuando existe una cara inequívoca.
                rows = np.full((len(images), 15), np.nan, dtype=np.float32)
                for i, image in enumerate(images):
                    _, faces = detector.detect(image)
                    n = 0 if faces is None else len(faces)
                    counts.append(n)
                    if n == 1:
                        rows[i] = faces[0]
                results[f"{key}_{threshold}"] = np.column_stack((counts, rows))
    np.savez(args.output, **results)


if __name__ == "__main__":
    main()
