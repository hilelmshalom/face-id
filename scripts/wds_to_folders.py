"""Subset de MS1MV2 (WebDataset: <key>.jpg + <key>.cls) -> <out>/<identidad>/<key>.jpg, del tamaño de CASIA.

Elige --ids identidades al azar y de su pool toma --images imágenes al azar. Los JPEG se copian sin recodificar.
Con --store, además copia esas carpetas (ya alineadas a 112) a un CropStore de faceid.train.data: es el paso
`align_dataset.py --layout folders --already-aligned` del lab con el que se armó ms1mv2_112 (corridas M).

    uv run python scripts/wds_to_folders.py --src <ms1mv2 wds> --out $FR_DATA/ms1mv2_folders --ids 10572 \
        --images 490503 --store $FR_DATA/ms1mv2_112
"""
from __future__ import annotations

import argparse
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np


def iter_members(src: Path, ext: str):
    for shard in sorted(src.glob("*.tar")):
        with tarfile.open(shard) as t:
            for m in t:
                if m.isfile() and m.name.endswith(ext):
                    yield m.name[: -len(ext)], t, m


def select(labels: dict[str, int], n_ids: int, n_images: int, seed: int = 0) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    ids = np.unique(list(labels.values()))
    chosen = set(rng.choice(ids, size=n_ids, replace=False).tolist())
    pool = sorted(k for k, c in labels.items() if c in chosen)
    if len(pool) > n_images:
        pool = [pool[i] for i in rng.choice(len(pool), size=n_images, replace=False)]
    counts = Counter(labels[k] for k in pool)
    # una identidad con 1 foto no puede formar pares genuinos
    return {k: labels[k] for k in pool if counts[labels[k]] >= 2}


def folders_to_store(src: Path, out: Path, image_size: int = 112) -> None:
    """<src>/<identidad>/<foto>.jpg ya alineadas -> CropStore (mismo orden, etiquetas y meta que align_dataset.py)."""
    import sys

    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from faceid.train import data as fdata

    files = sorted(f for f in src.glob("*/*") if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    store = fdata.create_store(out, len(files), image_size)
    names: dict[str, int] = {}
    labels, paths = [], []
    for i, f in enumerate(files):
        img = np.asarray(Image.open(f).convert("RGB"))
        if img.shape[:2] != (image_size, image_size):
            raise SystemExit(f"{f}: {img.shape[:2]} != {image_size} (no está alineado)")
        store[i] = img
        labels.append(names.setdefault(f.parent.name, len(names)))
        paths.append(f"{f.parent.name}/{f.name}")
    store.flush()
    fdata.finalize_store(out, np.array(labels), {"source": "ms1mv2", "version": src.name, "license": "investigación",
                                                 "align": "afin", "detector": "none", "degradation": "none",
                                                 "image_size": image_size, "n_seen": len(files), "n_failed": 0,
                                                 "detect_rate": 1.0}, names=list(names), paths=paths)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ids", required=True, type=int)
    p.add_argument("--images", required=True, type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--store", type=Path, help="además, escribir el CropStore de entrenamiento en esta carpeta")
    a = p.parse_args(argv)

    labels = {key: int(t.extractfile(m).read()) for key, t, m in iter_members(a.src, ".cls")}
    keep = select(labels, a.ids, a.images, a.seed)
    written = 0
    for key, t, m in iter_members(a.src, ".jpg"):
        if key not in keep:
            continue
        d = a.out / f"{keep[key]:06d}"
        d.mkdir(parents=True, exist_ok=True)
        # Path(key).name: el nombre viene de un tar de terceros, no puede escapar de la carpeta
        (d / f"{Path(key).name}.jpg").write_bytes(t.extractfile(m).read())
        written += 1
    assert written == len(keep), f"escritas {written} de {len(keep)} (¿claves repetidas o sin .jpg?)"
    print(f"{written} imágenes, {len(set(keep.values()))} identidades (de {len(labels)} y {len(set(labels.values()))})")
    if a.store:
        folders_to_store(a.out, a.store)


if __name__ == "__main__":
    main()
