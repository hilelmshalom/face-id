"""Identidad fija de los datasets: de dónde salen, en qué versión y cómo verificarlos."""

import hashlib
from pathlib import Path

# revisión fija: las imágenes se identifican por posición (shard, fila), que solo es estable en un commit dado
CASIA_REPO = "SaffalPoosh/casia_web_face"
CASIA_REV = "08863130fcd1bbdfcbd91442359b80b01d1db741"
CASIA_GCS_PREFIX = f"casia_web_face/{CASIA_REV}"  # copia propia en el bucket, misma estructura que HF


def casia_expected_sha256() -> dict[str, str]:
    """sha256 que HF publica para cada parquet de la revisión fija: {ruta relativa: sha256}."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(CASIA_REPO, revision=CASIA_REV, files_metadata=True)
    return {s.rfilename: s.lfs.sha256 for s in info.siblings if s.rfilename.endswith(".parquet")}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(2**24):
            h.update(chunk)
    return h.hexdigest()


def casia_bucket_missing(bucket, expected: dict[str, str]) -> list[str]:
    """Archivos que faltan en el bucket o cuyo sha256 registrado no coincide con HF. [] = copia verificada."""
    missing = []
    for name, h in sorted(expected.items()):
        blob = bucket.get_blob(f"{CASIA_GCS_PREFIX}/{name}")
        if blob is None or (blob.metadata or {}).get("sha256") != h:
            missing.append(name)
    return missing
