"""Copia CASIA-WebFace (HF, revisión fija) al bucket de GCS: nuestra copia es la fuente de verdad.

Uso (en el lab, con .env completo):
  uv run python scripts/mirror_casia.py download  # HF -> $FACEID_DATA/raw/casia_hf, verifica sha256
  uv run python scripts/mirror_casia.py upload    # local -> $GCS_BUCKET/<CASIA_GCS_PREFIX>/, verifica
  uv run python scripts/mirror_casia.py check     # están los 20 en el bucket, con el sha256 de HF registrado
Todo es idempotente: si se corta (p. ej. el reset de las 07:30), se vuelve a correr y sigue.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download

from faceid.datasets import CASIA_GCS_PREFIX, CASIA_REPO, CASIA_REV

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
if "GOOGLE_APPLICATION_CREDENTIALS" in os.environ:  # dotenv no expande "~"
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.expanduser(os.environ["GOOGLE_APPLICATION_CREDENTIALS"])
LOCAL = Path(os.environ["FACEID_DATA"]) / "raw" / "casia_hf"


def expected() -> dict[str, str]:
    """sha256 que HF publica para cada parquet de la revisión fija."""
    info = HfApi().dataset_info(CASIA_REPO, revision=CASIA_REV, files_metadata=True)
    return {s.rfilename: s.lfs.sha256 for s in info.siblings if s.rfilename.endswith(".parquet")}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(2**24):
            h.update(chunk)
    return h.hexdigest()


def bucket():
    from google.cloud import storage

    return storage.Client().bucket(os.environ["GCS_BUCKET"].removeprefix("gs://"))


def download(exp):
    snapshot_download(CASIA_REPO, repo_type="dataset", revision=CASIA_REV, local_dir=LOCAL,
                      allow_patterns=list(exp))
    bad = [n for n, h in sorted(exp.items()) if sha256(LOCAL / n) != h]
    if bad:  # borrar los corruptos para que la próxima corrida los baje de nuevo
        for n in bad:
            (LOCAL / n).unlink()
        sys.exit(f"sha256 distinto en {bad}: borrados, volver a correr download")
    print(f"OK: {len(exp)} parquet en {LOCAL}, sha256 verificados")


def upload(exp):
    b = bucket()
    for name, h in sorted(exp.items()):
        blob = b.get_blob(f"{CASIA_GCS_PREFIX}/{name}")
        if blob and (blob.metadata or {}).get("sha256") == h:
            print(f"ya está: {name}")
            continue
        local = LOCAL / name
        if sha256(local) != h:
            sys.exit(f"{local} no coincide con HF: correr download primero")
        blob = b.blob(f"{CASIA_GCS_PREFIX}/{name}")
        blob.metadata = {"sha256": h, "source": f"hf://datasets/{CASIA_REPO}@{CASIA_REV}/{name}"}
        blob.upload_from_filename(local, checksum="crc32c")  # GCS rechaza la subida si se corrompe en tránsito
        print(f"subido: {name}")
    manifest = {"repo": CASIA_REPO, "revision": CASIA_REV, "sha256": exp}
    b.blob(f"{CASIA_GCS_PREFIX}/manifest.json").upload_from_string(json.dumps(manifest, indent=1),
                                                                    content_type="application/json")
    check(exp)


def check(exp):
    b = bucket()
    missing = [n for n, h in sorted(exp.items())
               if not (blob := b.get_blob(f"{CASIA_GCS_PREFIX}/{n}")) or (blob.metadata or {}).get("sha256") != h]
    if missing:
        sys.exit(f"faltan o no coinciden en el bucket: {missing}")
    print(f"OK: {len(exp)} parquet en {os.environ['GCS_BUCKET']}/{CASIA_GCS_PREFIX}")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cmd.add_argument("step", choices=["download", "upload", "check"])
    step = cmd.parse_args().step
    {"download": download, "upload": upload, "check": check}[step](expected())
