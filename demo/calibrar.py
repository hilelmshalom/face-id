"""Calibra el umbral abierto en CASIA val y emite únicamente estadísticas agregadas."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from demo.modelo import CAPACIDAD, DETECTOR_HASH, PESOS, RUN, Modelo, datos_locales

ROOT = Path(__file__).resolve().parents[1]


def medir(vectores, etiquetas, porcentaje=1):
    # Separar personas de galería y desconocidos. Nunca usar el alta como sonda.
    rng = np.random.default_rng(0)
    ids, cuentas = np.unique(etiquetas, return_counts=True)
    ids = rng.permutation(ids[cuentas >= 2])
    if len(ids) <= CAPACIDAD:
        raise ValueError("Faltan identidades válidas para el ensayo abierto.")
    galeria = ids[:CAPACIDAD]
    altas = [np.flatnonzero(etiquetas == identidad)[0] for identidad in galeria]
    sondas = np.flatnonzero(~np.isin(np.arange(len(etiquetas)), altas))
    puntajes = vectores[sondas] @ vectores[altas].T
    mejores = puntajes.max(axis=1)
    conocidas = np.isin(etiquetas[sondas], galeria)
    desconocidas = np.sort(mejores[~conocidas])[::-1]
    # Corte que respeta el porcentaje elegido de falsas identificaciones abiertas.
    limite = np.nextafter(
        desconocidas[len(desconocidas) * porcentaje // 100], np.float32(np.inf)
    )
    aciertos = (galeria[puntajes.argmax(axis=1)] == etiquetas[sondas]) & (
        mejores >= limite
    )
    return {
        "umbral": float(limite),
        "galeria": CAPACIDAD,
        "sondas_conocidas": int(conocidas.sum()),
        "identificadas": int(aciertos.sum()),
        "sondas_desconocidas": len(desconocidas),
        "falsas_identificaciones": int((desconocidas >= limite).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=datos_locales())
    parser.add_argument("--modelo", choices=PESOS, default=RUN)
    args = parser.parse_args()
    modelo = Modelo(args.datos, args.modelo)
    ids = np.loadtxt(ROOT / "splits/casia_val_ids.txt", dtype=int)
    tabla = pq.read_table(
        args.datos / "derived/casia_val.parquet", columns=["label", "k", "image"]
    )
    if set(tabla["label"].unique().to_pylist()) != set(ids):
        raise ValueError(
            "El parquet debe coincidir con el split CASIA val del repositorio."
        )
    vectores, etiquetas = [], []
    intentos = 0
    for fila in tabla.filter(np.asarray(tabla["k"]) < 12).to_pylist():
        imagen = cv2.imdecode(np.frombuffer(fila["image"], np.uint8), cv2.IMREAD_COLOR)
        caras = modelo.caras(imagen)
        intentos += 1
        if len(caras) == 1:
            vectores.append(modelo.vectores(imagen, caras.points)[0])
            etiquetas.append(fila["label"])
    resultado = medir(np.stack(vectores), np.array(etiquetas))
    print(
        json.dumps(
            dict(
                fuente="CASIA val",
                checkpoint_sha256=PESOS[args.modelo],
                flexible=medir(np.stack(vectores), np.array(etiquetas), 5),
                detector_sha256=DETECTOR_HASH,
                fotos_evaluadas=intentos,
                con_una_cara=len(etiquetas),
                **resultado,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
