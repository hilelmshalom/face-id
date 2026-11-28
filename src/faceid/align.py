"""Alineación facial. Por ahora solo la plantilla; la transformación llega en el notebook 02."""

import numpy as np

# Posición canónica de 5 landmarks en un crop 112×112 (insightface, utils/face_align.py: arcface_dst).
# Orden: ojo izq., ojo der., nariz, comisura izq., comisura der. ("izq." = lado izquierdo de la imagen).
ARCFACE_TEMPLATE_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)
