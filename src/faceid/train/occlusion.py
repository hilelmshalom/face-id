"""Oclusiones post-alineación compartidas por las arquitecturas."""
import numpy as np


def rectangle(shape, coverage, rng):
    h, w = shape[:2]
    if not 0 < coverage <= 1:
        raise ValueError("cobertura fuera de (0, 1]")
    # Relación de aspecto variable; redondear al rectángulo de píxeles más cercano.
    area = h * w * coverage
    rh = int(np.clip(round(np.sqrt(area * rng.uniform(0.75, 1.33))), np.ceil(area / w), h))
    rw = int(np.clip(round(area / rh), 1, w))
    y = int(rng.integers(h - rh + 1))
    x = int(rng.integers(w - rw + 1))
    return y, x, rh, rw


def apply_rectangle(image, box):
    result = image.copy()
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    y, x, h, w = box
    result[y:y+h, x:x+w] = 127
    mask[y:y+h, x:x+w] = 1
    return result, mask


def training_crop(image, row, epoch, seed, flip_p):
    rng = np.random.default_rng([seed, epoch, row])
    box = rectangle(image.shape, rng.uniform(.1, .4), rng) if rng.random() < .5 else (0, 0, 0, 0)
    image, mask = apply_rectangle(image, box)
    if rng.random() < flip_p:
        image, mask = image[:, ::-1].copy(), mask[:, ::-1].copy()
    return image, mask
