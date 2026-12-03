# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "onnxruntime-gpu[cuda,cudnn]==1.32.0",
#   "opencv-python-headless", "numpy", "pandas", "pyarrow", "python-dotenv",
# ]
# ///
"""Calcula los cachés de $FACEID_DATA/derived que usa el notebook 02 (y después el 03 y el 05).

  lfw        13.233 fotos -> lfw_112.npy (crops alineados) + lfw_meta.parquet (status, puntos, yaw, roll)
  casia-val  fotos de validación (derived/casia_val.parquet) -> casia_val_landmarks.parquet (NME, yaw, roll)
  all        las dos

Se procesa por tandas y cada una se guarda al terminar: si se corta (reset de las 07:30, SSH, reinicio),
volver a correr el mismo comando sigue donde quedó. Al final une las tandas y las borra.

Lab, con GPU (entorno propio de uv: no toca el .venv ni se mezcla con el cuDNN de torch):
  nohup setsid uv run --script scripts/build_derived.py all --device cuda > build_derived.log 2>&1 &
  tail -n 3 build_derived.log          # nunca tail -f
Laptop, CPU (entorno del proyecto):
  uv run python scripts/build_derived.py all
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # `uv run --script` no instala el paquete faceid
from faceid.detect import SCRFD, yunet_faces
from faceid.preprocess import measure_crop, preprocess

load_dotenv(ROOT / ".env")
DATA = Path(os.environ["FACEID_DATA"])


def atomic(write, path):
    """Escribe a un temporal y renombra: una interrupción nunca deja un archivo a medias."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def save_npy(arr):
    def write(path):
        with open(path, "wb") as f:
            np.save(f, arr)
    return write


def save_parquet(df):
    return lambda path: df.to_parquet(path, index=False)


def build(name, n_items, chunk, out, process, with_crops):
    """process(lo, hi) -> (crops o None, DataFrame). Reanudable; al final une las tandas y las borra."""
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    n_chunks, t0, done = -(-n_items // chunk), time.time(), 0
    for c in range(n_chunks):
        lo, hi = c * chunk, min((c + 1) * chunk, n_items)
        meta_path = parts / f"{name}_{c:03d}.parquet"
        if meta_path.exists():
            print(f"[{name}] tanda {c + 1}/{n_chunks} ya estaba hecha", flush=True)
            continue
        crops, meta = process(lo, hi)
        if with_crops:
            atomic(save_npy(crops), parts / f"{name}_{c:03d}.npy")
        atomic(save_parquet(meta), meta_path)  # la meta va última: marca la tanda hecha
        done += hi - lo
        rate = done / (time.time() - t0)
        print(f"[{name}] {hi}/{n_items} · {rate:.1f} foto/s · faltan ~{(n_items - hi) / rate / 60:.1f} min", flush=True)

    meta = pd.concat([pd.read_parquet(parts / f"{name}_{c:03d}.parquet") for c in range(n_chunks)], ignore_index=True)
    assert len(meta) == n_items, f"{name}: {len(meta)} filas, se esperaban {n_items}"
    if with_crops:
        crops = np.concatenate([np.load(parts / f"{name}_{c:03d}.npy") for c in range(n_chunks)])
        assert len(crops) == n_items
        atomic(save_npy(crops), out / f"{name}_112.npy")
    atomic(save_parquet(meta), out / (f"{name}_meta.parquet" if with_crops else f"{name}_landmarks.parquet"))
    for f in parts.glob(f"{name}_*"):
        f.unlink()
    return meta


def build_lfw(scrfd, args):
    files = sorted((DATA / "raw/lfw").glob("*/*.jpg"))[: args.limit]
    assert files, f"no hay fotos en {DATA / 'raw/lfw'}"
    yunet_path = DATA / "models/face_detection_yunet_2023mar.onnx"
    yunet = cv2.FaceDetectorYN.create(str(yunet_path), "", (112, 112)) if yunet_path.is_file() else None
    if yunet is None:
        print(f"aviso: sin {yunet_path.name}, yunet_n_faces queda en NaN")

    def process(lo, hi):
        crops, rows = np.zeros((hi - lo, 112, 112, 3), np.uint8), []
        for j, f in enumerate(files[lo:hi]):
            img = cv2.imread(str(f))
            assert img is not None, f"no pude leer {f}"
            crops[j], info = preprocess(img, scrfd)
            pts = info.pop("points")
            n_yunet = np.nan
            if yunet is not None:
                yunet.setInputSize(img.shape[1::-1])
                n_yunet = len(yunet_faces(yunet.detect(img)[1]))
            rows.append({"file": f"{f.parent.name}/{f.name}", **info,
                         "points": None if pts is None else pts.ravel().tolist(), "yunet_n_faces": n_yunet})
        return crops, pd.DataFrame(rows)

    meta = build("lfw", len(files), args.chunk, args.out, process, with_crops=True)
    assert list(meta.file) == [f"{f.parent.name}/{f.name}" for f in files], "el orden de las fotos cambió"
    print(f"[lfw] status: {meta.status.value_counts().to_dict()}")


def build_casia_val(scrfd, args):
    src = DATA / "derived/casia_val.parquet"
    assert src.is_file(), f"falta {src}: correr scripts/extract_casia_val.py"
    val = pd.read_parquet(src, columns=["label", "k", "image"]).iloc[: args.limit]

    def process(lo, hi):
        rows = []
        for r in val.iloc[lo:hi].itertuples():
            img = cv2.imdecode(np.frombuffer(r.image, np.uint8), cv2.IMREAD_COLOR)
            rows.append({"label": r.label, "k": r.k, **measure_crop(img, scrfd)})
        return None, pd.DataFrame(rows)

    meta = build("casia_val", len(val), args.chunk, args.out, process, with_crops=False)
    assert (meta[["label", "k"]].to_numpy() == val[["label", "k"]].to_numpy()).all(), "el orden cambió"
    print(f"[casia_val] sin cara: {(meta.n_faces == 0).sum()} · NME mediano {meta.nme.median():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["lfw", "casia-val", "all"])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="cuda falla si onnxruntime no puede usar la GPU (no cae a CPU en silencio)")
    ap.add_argument("--chunk", type=int, default=1000, help="fotos por tanda guardada")
    ap.add_argument("--limit", type=int, help="solo pruebas: las primeras N fotos")
    ap.add_argument("--out", type=Path, default=DATA / "derived", help="carpeta de salida")
    args = ap.parse_args()

    providers = ("CUDAExecutionProvider", "CPUExecutionProvider") if args.device == "cuda" else ("CPUExecutionProvider",)
    scrfd = SCRFD(DATA / "models/buffalo_l/det_10g.onnx", providers=providers)
    print(f"SCRFD en {scrfd.provider} · salida: {args.out}", flush=True)
    if args.what in ("lfw", "all"):
        build_lfw(scrfd, args)
    if args.what in ("casia-val", "all"):
        build_casia_val(scrfd, args)
