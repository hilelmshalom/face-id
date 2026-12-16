"""Datos: crops alineados 112x112 guardados como memmap uint8, split por identidad y pares de validación.

Intuición del formato: decodificar ~500K JPEG por época deja a la 4090 esperando al dataloader
(lab_gpu14.md, "GPU al 30–50%"). Por eso `scripts/prep_train_data.py` detecta, alinea y escribe UNA vez
todos los crops en un arreglo `images.u8` (N, 112, 112, 3) RGB; después leer una imagen es indexar memoria.

Formato de una carpeta de datos (`data.root`):
    images.u8      memmap uint8 (N, S, S, 3), RGB, ya alineado con faceid.train.align.norm_crop
    labels.npy     int64 (N,), id de identidad 0..C-1
    meta.json      {"n", "image_size", "source", "version", "license", "align", "detector", "n_identities", ...}
    names.txt      (opcional) nombre de la identidad c en la línea c
    paths.txt      (opcional) ruta relativa de origen de cada fila (LFW la necesita para mapear pairs.txt)

Regla del split (datasets.md, leakage 2 y 5): la validación se separa POR IDENTIDAD, no por imagen.
El checkpoint y los hiperparámetros se eligen con `val/eer` sobre identidades que el modelo nunca vio.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

MEAN, STD = 0.5, 0.5  # (x/255 - 0.5)/0.5, la normalización de InsightFace [C]


# ----------------------------------------------------------------------------- tensores
def to_tensor(img_u8: np.ndarray) -> torch.Tensor:
    """HWC uint8 RGB (o lote NHWC) -> CHW float normalizado a [-1, 1]."""
    x = torch.from_numpy(np.ascontiguousarray(img_u8)).float().div_(255.0).sub_(MEAN).div_(STD)
    return x.permute(0, 3, 1, 2) if x.ndim == 4 else x.permute(2, 0, 1)


# ----------------------------------------------------------------------------- almacenamiento
@dataclass
class CropStore:
    """Crops alineados + etiquetas. `images` es un memmap (datos reales) o un ndarray (sintético)."""

    images: np.ndarray
    labels: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    names: list[str] | None = None
    paths: list[str] | None = None

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def n_identities(self) -> int:
        return int(self.labels.max()) + 1 if len(self.labels) else 0

    @classmethod
    def open(cls, root: str | Path) -> CropStore:
        root = Path(root)
        meta = json.loads((root / "meta.json").read_text())
        s = int(meta["image_size"])
        images = np.memmap(root / "images.u8", dtype=np.uint8, mode="r", shape=(int(meta["n"]), s, s, 3))
        labels = np.load(root / "labels.npy")
        rd = lambda f: (root / f).read_text().splitlines() if (root / f).exists() else None
        return cls(images, labels, meta, rd("names.txt"), rd("paths.txt"))


def create_store(root: str | Path, n: int, image_size: int = 112) -> np.memmap:
    """Memmap escribible (lo usa `scripts/wds_to_folders.py --store`). Al terminar, llamar a `finalize_store`."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    return np.memmap(root / "images.u8", dtype=np.uint8, mode="w+", shape=(n, image_size, image_size, 3))


def finalize_store(root: str | Path, labels: np.ndarray, meta: Mapping[str, Any], names=None, paths=None) -> None:
    root = Path(root)
    np.save(root / "labels.npy", np.asarray(labels, np.int64))
    meta = {**meta, "n": len(labels), "n_identities": int(np.max(labels)) + 1 if len(labels) else 0}
    (root / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    if names is not None:
        (root / "names.txt").write_text("\n".join(map(str, names)) + "\n")
    if paths is not None:
        (root / "paths.txt").write_text("\n".join(map(str, paths)) + "\n")


# ----------------------------------------------------------------------------- split y pares
def split_by_identity(labels: np.ndarray, val_frac: float = 0.02, seed: int = 0, min_val_ids: int = 20):
    """Separa identidades (no imágenes) en train / val.

    Devuelve (train_idx, val_idx, train_label_map) donde train_label_map[label_original] = label contiguo 0..C_train-1
    (la cabeza de pérdida necesita clases contiguas). La semilla del split es fija y va a la config:
    es parte del preregistro (diseno_experimental_v2, §5).
    """
    labels = np.asarray(labels)
    ids = np.unique(labels)
    rng = np.random.default_rng(seed)
    n_val = max(min_val_ids, round(val_frac * len(ids)))
    if n_val >= len(ids):
        raise ValueError(f"val necesita {n_val} identidades y hay {len(ids)}")
    val_ids = set(rng.choice(ids, size=n_val, replace=False).tolist())
    is_val = np.array([l in val_ids for l in labels])
    train_ids = np.array(sorted(set(ids.tolist()) - val_ids))
    label_map = {int(c): k for k, c in enumerate(train_ids)}
    return np.nonzero(~is_val)[0], np.nonzero(is_val)[0], label_map


def make_pairs(labels: np.ndarray, n_pairs: int = 6000, n_folds: int = 10, seed: int = 0) -> np.ndarray:
    """Pares de verificación al estilo LFW sobre un subconjunto: mitad genuinos, mitad impostores, en folds.

    `labels[i]` es la identidad de la fila i del subconjunto. Devuelve int64 (P, 4): (i_a, i_b, same, fold),
    índices relativos al subconjunto. Determinístico dada la semilla.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    by_id: dict[int, np.ndarray] = {}
    for c in np.unique(labels):
        by_id[int(c)] = np.nonzero(labels == c)[0]
    multi = [c for c, v in by_id.items() if len(v) >= 2]
    ids = list(by_id)
    if not multi or len(ids) < 2:
        raise ValueError("hacen falta identidades con >=2 imágenes y >=2 identidades")
    per_fold = n_pairs // (2 * n_folds)
    rows = []
    for fold in range(n_folds):
        for _ in range(per_fold):
            c = multi[rng.integers(len(multi))]
            a, b = rng.choice(by_id[c], size=2, replace=False)
            rows.append((a, b, 1, fold))
        for _ in range(per_fold):
            c1, c2 = rng.choice(len(ids), size=2, replace=False)
            rows.append((rng.choice(by_id[ids[c1]]), rng.choice(by_id[ids[c2]]), 0, fold))
    return np.asarray(rows, np.int64)


# ----------------------------------------------------------------------------- Dataset de torch
class CropDataset(Dataset):
    """Filas `indices` de un CropStore; etiqueta remapeada con `label_map`. Aumento: flip horizontal."""

    def __init__(self, store: CropStore, indices: np.ndarray, label_map: Mapping[int, int] | None = None,
                 flip_p: float = 0.5, occlusion: bool = False, seed: int = 0):
        self.store, self.indices, self.label_map, self.flip_p = store, np.asarray(indices), label_map, flip_p
        self.occlusion, self.seed, self.epoch = occlusion, seed, 0
        lab = store.labels[self.indices]
        self.targets = np.array([label_map[int(l)] for l in lab]) if label_map is not None else lab

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int):
        img = np.asarray(self.store.images[self.indices[k]])
        if self.occlusion:
            from .occlusion import training_crop
            img, mask = training_crop(img, int(self.indices[k]), self.epoch, self.seed, self.flip_p)
            return to_tensor(img), int(self.targets[k]), torch.from_numpy(mask[None])
        if self.flip_p and torch.rand(()).item() < self.flip_p:  # torch: cada worker tiene su semilla
            img = img[:, ::-1]
        return to_tensor(img), int(self.targets[k])


# ----------------------------------------------------------------------------- sintético (smoke)
def synthetic_store(n_ids: int = 64, per_id: int = 16, image_size: int = 112, seed: int = 0,
                    noise: float = 0.10) -> CropStore:
    """Crops "sintéticos" sin personas reales: un patrón de baja frecuencia por identidad + jitter por muestra.

    Sirve para probar el pipeline de punta a punta (dataloader, backbone, pérdida, validación, W&B) en segundos.
    No dice nada sobre caras: sus números NO van al informe.
    """
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 1, size=(n_ids, 8, 8, 3))
    up = image_size // 8
    imgs = np.empty((n_ids * per_id, image_size, image_size, 3), np.uint8)
    for c in range(n_ids):
        pat = np.kron(base[c], np.ones((up, up, 1)))
        for k in range(per_id):
            dy, dx = rng.integers(-3, 4, size=2)
            x = np.roll(pat, (dy, dx), axis=(0, 1)) * rng.uniform(0.8, 1.2) + rng.normal(0, noise, pat.shape)
            imgs[c * per_id + k] = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    labels = np.repeat(np.arange(n_ids), per_id)
    meta = {"source": "synthetic", "version": f"v1-seed{seed}", "license": "n/a (sintético)", "align": "synth",
            "detector": "none", "image_size": image_size, "n": len(labels), "n_identities": n_ids}
    return CropStore(imgs, labels, meta)


# ----------------------------------------------------------------------------- desde la config
def build(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Arma train y validación según `cfg['data']`. Devuelve un dict con store, train_ds, n_classes, val_idx, val_pairs."""
    d = cfg["data"]
    if d["kind"] == "synthetic":
        store = synthetic_store(d.get("n_ids", 64), d.get("per_id", 16), d.get("image_size", 112), d.get("seed", 0))
    elif d["kind"] == "memmap":
        store = CropStore.open(d["root"])
    else:
        raise ValueError(f"data.kind desconocido: {d['kind']!r} (synthetic | memmap)")
    tr, va, label_map = split_by_identity(store.labels, d.get("val_frac", 0.02), d.get("split_seed", 0),
                                          d.get("min_val_ids", 20))
    train_ds = CropDataset(store, tr, label_map, flip_p=d.get("flip_p", 0.5),
                           occlusion=d.get("occlusion", False), seed=cfg.get("run", {}).get("seed", 0))
    val_pairs = make_pairs(store.labels[va], d.get("val_pairs", 6000), 10, d.get("split_seed", 0))
    return {"store": store, "train_ds": train_ds, "n_classes": len(label_map), "train_idx": tr,
            "val_idx": va, "val_pairs": val_pairs, "label_map": label_map}
