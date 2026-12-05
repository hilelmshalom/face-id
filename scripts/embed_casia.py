# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "onnxruntime-gpu[cuda,cudnn]==1.32.0",
#   "opencv-python-headless", "numpy", "pandas", "pyarrow", "python-dotenv",
# ]
# ///
"""Embeddings w600k_r50 de todo CASIA-WebFace (los 20 shards), para buscar solapamiento con LFW (notebook 03).

Las fotos de CASIA ya vienen alineadas: PNG -> RGB -> to_input -> red, igual que la celda de CASIA val.
Escribe en $FACEID_DATA/derived:
  casia_emb_w600k_r50.npy       (N, 512) float32 sin normalizar, en orden (shard, fila)
  casia_emb_meta.parquet        label, k, shard, row (k = k-ésima foto de la persona, como en los splits)
Reanudable por shard: si se corta, volver a correr sigue donde quedó.

Lab (GPU, entorno propio de uv):
  nohup setsid uv run --script scripts/embed_casia.py --device cuda > embed_casia.log 2>&1 &
  tail -n 3 embed_casia.log          # nunca tail -f
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import pyarrow.parquet as pq
from build_derived import DATA, ROOT, atomic, save_npy, save_parquet

sys.path.insert(0, str(ROOT / "src"))
from faceid.preprocess import to_input

OUT = DATA / "derived"
SHARDS = sorted((DATA / "raw/casia_hf/data").glob("train-*.parquet"))


def decode(png):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    assert len(SHARDS) == 20, f"se esperaban 20 shards en {DATA / 'raw/casia_hf/data'}"

    opts = ort.SessionOptions()
    opts.log_severity_level = 3  # el ONNX declara batch 1: sin esto avisa en cada lote, aunque funciona
    providers = ["CUDAExecutionProvider"] if args.device == "cuda" else ["CPUExecutionProvider"]
    if args.device == "cuda":
        ort.preload_dlls()  # carga las libs CUDA instaladas con pip, como en faceid.detect.SCRFD
    session = ort.InferenceSession(str(DATA / "models/buffalo_l/w600k_r50.onnx"), opts, providers=providers)
    assert session.get_providers()[0] == providers[0], f"onnxruntime no pudo usar {providers[0]}"
    name = session.get_inputs()[0].name
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    pool, t0, done = ThreadPoolExecutor(16), time.time(), 0  # cv2 suelta el GIL: decodificar en paralelo

    for path in SHARDS:
        shard = path.stem.split("-")[1]
        meta_path = parts / f"casia_emb_{shard}.parquet"
        if meta_path.exists():
            print(f"shard {shard} ya estaba hecho", flush=True)
            continue
        table = pq.read_table(path, columns=["label", "image"])
        pngs = table.column("image").combine_chunks().field("bytes").to_pylist()
        emb = np.concatenate([session.run(None, {name: to_input(np.stack(list(pool.map(decode, pngs[i:i + args.batch]))))})[0]
                              for i in range(0, len(pngs), args.batch)])
        assert emb.shape == (len(pngs), 512) and np.isfinite(emb).all()
        atomic(save_npy(emb), parts / f"casia_emb_{shard}.npy")
        meta = pd.DataFrame({"label": table.column("label").to_numpy(), "shard": shard, "row": np.arange(len(pngs))})
        atomic(save_parquet(meta), meta_path)  # la meta va última: marca el shard hecho
        done += len(pngs)
        print(f"shard {shard}: {len(pngs)} fotos · {done / (time.time() - t0):.0f} foto/s", flush=True)

    shards = [p.stem.split("-")[1] for p in SHARDS]
    emb = np.concatenate([np.load(parts / f"casia_emb_{s}.npy") for s in shards])
    meta = pd.concat([pd.read_parquet(parts / f"casia_emb_{s}.parquet") for s in shards], ignore_index=True)
    meta.insert(1, "k", meta.groupby("label").cumcount())  # mismo k que extract_casia_val: orden (shard, fila)
    assert len(meta) == len(emb)
    counts = pd.read_csv(DATA / "raw/casia_hf/label_counts.csv").groupby("label")["n"].sum()
    assert (meta.groupby("label").size() == counts.sort_index()).all(), "conteo por identidad distinto"
    atomic(save_npy(emb), OUT / "casia_emb_w600k_r50.npy")
    atomic(save_parquet(meta), OUT / "casia_emb_meta.parquet")
    for f in parts.glob("casia_emb_*"):
        f.unlink()
    print(f"OK: {len(meta)} fotos de {meta.label.nunique()} identidades -> {OUT / 'casia_emb_w600k_r50.npy'}")
