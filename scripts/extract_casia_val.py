"""Extrae las fotos de validación de CASIA (splits/casia_val_ids.txt) a un solo parquet chico.

Uso: uv run python scripts/extract_casia_val.py
Lee   $FACEID_DATA/raw/casia_hf/data/*.parquet (los 20 shards, laptop o lab)
Escribe $FACEID_DATA/derived/casia_val.parquet con label, k, shard, row e image (bytes PNG originales).
k = k-ésima foto de la persona en orden (shard, fila), igual que en splits/casia_val_pairs.csv.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA = Path(os.environ["FACEID_DATA"])
SHARDS = sorted((DATA / "raw/casia_hf/data").glob("train-*.parquet"))
OUT = DATA / "derived/casia_val.parquet"

val = np.loadtxt(ROOT / "splits/casia_val_ids.txt", dtype=np.int64)
assert len(SHARDS) == 20, f"se esperaban 20 shards en {SHARDS[0].parent if SHARDS else DATA}"

parts = []
for path in SHARDS:
    pf = pq.ParquetFile(path)
    labels = pf.read(columns=["label"]).column("label").to_numpy()
    rows = np.flatnonzero(np.isin(labels, val))
    if not len(rows):
        continue
    # leer solo los row groups que tienen fotos de validación, no las ~450 MB del shard
    starts = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    group_of_row = np.searchsorted(starts, rows, side="right") - 1
    groups = np.unique(group_of_row)
    sizes = starts[groups + 1] - starts[groups]
    first_in_table = dict(zip(groups, np.cumsum(sizes) - sizes))  # dónde empieza cada group en la tabla leída
    idx = np.array([first_in_table[g] for g in group_of_row]) + rows - starts[group_of_row]
    images = pf.read_row_groups(groups.tolist(), columns=["image"]).column("image").combine_chunks().field("bytes")
    parts.append(pd.DataFrame({"label": labels[rows], "shard": path.stem.split("-")[1], "row": rows,
                               "image": images.take(pa.array(idx)).to_pylist()}))
    print(f"{path.name}: {len(rows)} fotos de validación")

df = pd.concat(parts, ignore_index=True)  # ya está en orden (shard, fila)
df.insert(1, "k", df.groupby("label").cumcount())

# autochequeos: todas las identidades, conteos iguales a label_counts.csv y k suficiente para los pares
counts = pd.read_csv(DATA / "raw/casia_hf/label_counts.csv").groupby("label")["n"].sum()
assert set(df.label) == set(val), "faltan identidades de validación"
assert (df.groupby("label").size() == counts[val].sort_index()).all(), "conteo por identidad distinto"
pairs = pd.read_csv(ROOT / "splits/casia_val_pairs.csv", comment="#")
have = set(zip(df.label, df.k))
assert all((l, k) in have for l, k in zip(pd.concat([pairs.label_a, pairs.label_b]), pd.concat([pairs.k_a, pairs.k_b]))), \
    "hay pares que apuntan a fotos inexistentes"

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(OUT, index=False)
print(f"OK: {len(df)} fotos de {df.label.nunique()} identidades -> {OUT} ({OUT.stat().st_size / 2**20:.0f} MiB)")
