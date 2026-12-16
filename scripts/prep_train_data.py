# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "insightface==0.7.3", "onnxruntime-gpu[cuda,cudnn]==1.32.0",
#   "opencv-python-headless", "numpy", "pyarrow", "huggingface-hub", "scikit-image", "pillow",
# ]
# ///
"""Crops alineados 112x112 para ENTRENAR (CASIA-WebFace) y evaluar (LFW), en el formato CropStore de faceid.train.data.

Es la cadena que generó los datos de todas las corridas de `watch-wizards/face-recognition`
(`casia-webface-crops:v0-20261119`): RetinaFace/SCRFD det_10g de buffalo_l (entrada 320, umbral 0,3),
cara centrada = argmax(área − 2·distancia² al centro), `norm_crop` a la plantilla ArcFace. Une en un paso
los dos scripts originales del lab (prep_casia v0 + convert_store: allá se guardaba BGR y se invertía después).

    uv run --script scripts/prep_train_data.py casia --out $FR_DATA/casia_112 --det .../det_10g.onnx
    uv run --script scripts/prep_train_data.py lfw   --out $FR_DATA/lfw_112 --lfw $FR_DATA/lfw --det ...

LFW en baja resolución (sonda de la evaluación): agregar `--scale 0.25` (niveles usados: 0.5, 0.25, 0.125).

LFW por pares para el estudio de oclusión (`scripts/eval_occlusion.py --lfw-v0`), misma cadena que el v0 del lab:

    uv run --script scripts/prep_train_data.py lfw-pares --out $FR_DATA/lfw112 --lfw $FR_DATA/lfw \
        --pairs $FR_DATA/pairs.txt --det ...

CASIA es reanudable por shard (state.json): tras el reset de las 07:30 se relanza el mismo comando.
Formato de salida: images.u8 (n,112,112,3) RGB, labels.npy, meta.json, names.txt (+ paths.txt en LFW).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from faceid.train.align import norm_crop  # noqa: E402  (solo numpy/skimage/cv2: no arrastra torch)

CASIA_REPO = "SaffalPoosh/casia_web_face"
CASIA_REV = "08863130fcd1bbdfcbd91442359b80b01d1db741"  # misma revisión que faceid.datasets y el bucket
DETECTOR = "RetinaFace det_10g (InsightFace buffalo_l), input 320x320, det_thresh 0.3"
SELECTION = "centrada: argmax(área − 2·distancia² al centro de la imagen)"


def load_detector(path: str):
    import onnxruntime as ort
    from insightface.model_zoo import get_model

    ort.preload_dlls()
    det = get_model(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    det.prepare(ctx_id=0, input_size=(320, 320), det_thresh=0.3)
    return det


def central_crop(det, bgr: np.ndarray) -> np.ndarray | None:
    """Crop RGB alineado de la cara centrada, o None si no hay cara."""
    bb, kps = det.detect(bgr, max_num=0, metric="default")
    if bb.shape[0] == 0:
        return None
    area = (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])
    cx, cy = bgr.shape[1] / 2, bgr.shape[0] / 2
    off = ((bb[:, 0] + bb[:, 2]) / 2 - cx) ** 2 + ((bb[:, 1] + bb[:, 3]) / 2 - cy) ** 2
    return norm_crop(bgr, kps[int(np.argmax(area - off * 2.0))], 112)[:, :, ::-1]


def lowres(img: np.ndarray, scale: float) -> np.ndarray:
    """Baja la resolución a `scale` y vuelve al tamaño original (bicúbico, con antialias de PIL)."""
    from PIL import Image

    h, w = img.shape[:2]
    small = Image.fromarray(img).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
    return np.asarray(small.resize((w, h), Image.BICUBIC))


def finalize(out: Path, n: int, labels: np.ndarray, meta: dict, names: list[str], paths: list[str] | None = None):
    """Recorta images.u8 a n filas y escribe lo que lee CropStore.open."""
    os.truncate(out / "images.u8", n * 112 * 112 * 3)
    labels = np.asarray(labels[:n], np.int64)
    np.save(out / "labels.npy", labels)
    meta = {**meta, "image_size": 112, "align": "afin", "detector": DETECTOR, "face_selection": SELECTION,
            "channel_order": "RGB", "n": n, "n_identities": int(labels.max()) + 1,
            "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (out / "names.txt").write_text("\n".join(names) + "\n")
    if paths is not None:
        (out / "paths.txt").write_text("\n".join(paths) + "\n")
    print(json.dumps({k: meta[k] for k in ("n", "n_identities", "labels_sha256")}), flush=True)


def casia(a):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    state_f = out / "state.json"
    st = json.loads(state_f.read_text()) if state_f.exists() else {"done_shards": [], "n": 0, "fails": 0, "id_map": {}}
    shards = sorted(f for f in list_repo_files(CASIA_REPO, repo_type="dataset", revision=CASIA_REV)
                    if f.endswith(".parquet"))
    cap = 520_000  # cota de filas (CASIA tiene ~494k fotos); finalize recorta a n
    imgs = np.memmap(out / "images.u8", np.uint8, "r+" if (out / "images.u8").exists() else "w+", shape=(cap, 112, 112, 3))
    labs = np.lib.format.open_memmap(out / "labels_cap.npy", "r+" if (out / "labels_cap.npy").exists() else "w+",
                                     dtype=np.int64, shape=(cap,))
    det = load_detector(a.det)
    n, fails, id_map, t0 = st["n"], st["fails"], st["id_map"], time.time()
    print(f"{len(shards)} shards; ya procesados: {len(st['done_shards'])}", flush=True)
    for si, sh in enumerate(shards):
        if sh in st["done_shards"]:
            continue
        tb = pq.read_table(hf_hub_download(CASIA_REPO, sh, repo_type="dataset", revision=CASIA_REV))
        icol = next(c for c in tb.column_names if c in ("image", "img", "jpg", "picture"))
        lcol = next((c for c in tb.column_names if c in ("label", "id", "identity", "person", "class")), None)
        for i in range(tb.num_rows):
            v = tb[icol][i].as_py()
            v = v.get("bytes") if isinstance(v, dict) else v
            bgr = cv2.imdecode(np.frombuffer(v, np.uint8), cv2.IMREAD_COLOR) if isinstance(v, (bytes, bytearray)) else None
            crop = central_crop(det, bgr) if bgr is not None else None
            if crop is None:
                fails += 1
                continue
            raw = str(tb[lcol][i].as_py()) if lcol else sh
            id_map.setdefault(raw, len(id_map))
            imgs[n], labs[n] = crop, id_map[raw]
            n += 1
        imgs.flush(); labs.flush()
        st.update(done_shards=st["done_shards"] + [sh], n=n, fails=fails, id_map=id_map)
        tmp = state_f.with_suffix(".tmp"); tmp.write_text(json.dumps(st)); tmp.replace(state_f)  # atómico
        print(f"shard {si + 1}/{len(shards)} · n={n} · ids={len(id_map)} · fallos={fails} · {time.time() - t0:.0f}s",
              flush=True)
    del imgs
    names = [None] * len(id_map)
    for raw, k in id_map.items():
        names[k] = raw
    finalize(out, n, np.asarray(labs), {"source": "casia-webface", "version": a.version,
                                        "origin": f"hf:{CASIA_REPO}@{CASIA_REV}", "n_detection_fails": fails,
                                        "license": "investigación no comercial; se distribuía a pedido (verificar condiciones)"},
             names)
    (out / "labels_cap.npy").unlink()
    print("PREP_CASIA_DONE", flush=True)


def lfw(a):
    root, out = Path(a.lfw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p.relative_to(root).as_posix() for p in root.glob("*/*.jpg"))
    imgs = np.memmap(out / "images.u8", np.uint8, "w+", shape=(len(files), 112, 112, 3))
    det = load_detector(a.det)
    names = sorted({f.split("/")[0] for f in files})
    idx = {nm: i for i, nm in enumerate(names)}
    labels, paths, fails = [], [], []
    for f in files:
        img = cv2.imread(str(root / f))
        if a.scale < 1:  # se degrada la foto original, antes de detectar: como una cámara mala
            img = lowres(img, a.scale)
        crop = central_crop(det, img)
        if crop is None:  # sin fila: eval_lfw.py reporta y excluye los pares que la usan
            fails.append(f)
            continue
        imgs[len(paths)] = crop
        labels.append(idx[f.split("/")[0]]); paths.append(f)
    imgs.flush(); del imgs
    finalize(out, len(paths), np.asarray(labels), {"source": "lfw", "version": "lfw-original",
                                                  "license": "LFW (uso de investigación)",
                                                  "n_detection_fails": len(fails), "fails": fails,
                                                  "scale": a.scale}, names, paths)
    print("PREP_LFW_DONE", flush=True)


def lfw_pares(a):
    """lfw_eval.npz: una fila por foto usada en pairs.txt + índices de los 6000 pares (formato del piloto v0).

    Una foto sin cara aborta: eval_occlusion.py exige cobertura completa (el v0 tuvo 0 fallos en 7.701 fotos).
    """
    from faceid.train.verification import parse_lfw_pairs

    pairs = parse_lfw_pairs(a.pairs)
    keys = sorted({x for p in pairs for x in p[:2]})
    det = load_detector(a.det)
    images = np.zeros((len(keys), 112, 112, 3), np.uint8)
    for i, rel in enumerate(keys):
        crop = central_crop(det, cv2.imread(str(Path(a.lfw) / rel)))
        if crop is None:
            raise SystemExit(f"sin cara: {rel}")
        images[i] = crop
    idx = {k: i for i, k in enumerate(keys)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "lfw_eval.npz", images=images, channel_order="RGB", keys=np.array(keys),
                        ia=np.array([idx[p[0]] for p in pairs]), ib=np.array([idx[p[1]] for p in pairs]),
                        label=np.array([p[2] for p in pairs], int), fold=np.array([p[3] for p in pairs]))
    print("PREP_LFW_PARES_DONE", images.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["casia", "lfw", "lfw-pares"])
    p.add_argument("--out", required=True)
    p.add_argument("--det", required=True, help="det_10g.onnx de buffalo_l")
    p.add_argument("--lfw", help="carpeta LFW original (<nombre>/<nombre>_NNNN.jpg)")
    p.add_argument("--pairs", help="solo lfw-pares: pairs.txt de LFW (View 2)")
    p.add_argument("--scale", type=float, default=1.0, help="solo LFW: baja resolución antes de detectar")
    p.add_argument("--version", default="v0-20261119", help="alias del artifact `dataset` en W&B")
    a = p.parse_args()
    {"casia": casia, "lfw": lfw, "lfw-pares": lfw_pares}[a.what](a)
