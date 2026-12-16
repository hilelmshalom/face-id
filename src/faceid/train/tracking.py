"""Tracking de experimentos con Weights & Biases (instancia CoreWeave Forge).

Un solo lugar para todo lo que toca W&B, así train, evaluación y notebooks registran
las corridas de la misma forma y cada tabla/figura del paper se puede rastrear a una
ejecución (README, sección Reproducibilidad).

Qué resuelve cada función:
    init_run              abre la corrida: entity/proyecto por variable de entorno, commit de git y config.
    preregister_tau       fija τ_LFW en la config ANTES de tocar la webcam; después no se puede cambiar.
    log_report            métricas de verificación (AUC, EER, TAR@FAR, FAR/FRR@τ) con prefijo de split.
    log_curves            ROC y FAR/FRR vs τ como figura (curvas, no caras).
    log_error_table       tabla de pares mal clasificados (ids, score, label); caras solo si la fuente es pública.
    log_dataset_version   artifact con hashes y conteos del dataset/split, sin subir imágenes.
    log_checkpoint        artifact `model` con pesos, métricas y formato de entrada/salida para la demo.
    log_face_samples      grilla + Table de muestras de un dataset público o sintético (chequeo de alineado).

Privacidad: se suben imágenes solo de fuentes en IMAGE_SOURCES_ALLOWED (LFW, CASIA-WebFace, sintéticas)
y a un proyecto privado. Las de la webcam/demo están bloqueadas en código: de los participantes solo
van métricas e ids (apodos, nunca nombres reales ni rutas de archivo). Nunca se suben embeddings.

Las métricas las calcula `faceid.train.verification`; este módulo
recibe sus resultados y no los recalcula.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import warnings
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PROJECT = "face-recognition"
REPO_DIR = Path(__file__).resolve().parents[3]  # src/faceid/train/tracking.py -> raíz del repo

# Splits que el protocolo permite evaluar una sola vez por corrida, con τ preregistrado.
ONCE_SPLITS = ("webcam",)
_once_seen: set[tuple[str, str]] = set()

# Fuentes cuyas imágenes se pueden subir a W&B (proyecto privado del team). Son datasets públicos de
# investigación o sintéticos. Agregar una fuente acá es una decisión explícita y queda en el commit:
# verificar antes que la licencia permita guardar copias en un servicio de terceros.
IMAGE_SOURCES_ALLOWED = {
    "lfw",            # Labeled Faces in the Wild: público, uso de investigación
    "casia-webface",  # investigación no comercial; se distribuía a pedido (verificar condiciones)
    "synthetic",      # imágenes generadas (sin personas reales)
}
# Fuentes que nunca se suben, aunque alguien las agregue arriba: datos de participantes con consentimiento
# limitado al TPF, guardados solo en la UE (Ley 25.326, art. 12) y con borrado comprometido.
IMAGE_SOURCES_BLOCKED = ("webcam", "demo", "enroll", "participant")

# Valores por defecto, editables: README pide documentar junto al modelo qué entra y qué sale.
MODEL_IO_DEFAULT = {
    "input": "crop alineado 112x112 RGB, píxeles (x/255 - 0.5)/0.5, alineación a la plantilla ArcFace de 5 landmarks",
    "output": "embedding f en R^512 sin normalizar; normalizar L2 y comparar con coseno",
}


# ----------------------------------------------------------------------------- utilidades
def run_name(backbone: str, loss: str, align: str, seed: int) -> str:
    """Nombre de corrida: {backbone}-{loss}-{align}-s{seed}, p. ej. mbf-arcface-afin-s0."""
    return f"{backbone}-{loss}-{align}-s{seed}"


def git_info(repo_dir: Path = REPO_DIR) -> dict[str, Any]:
    """Commit, rama y si hay cambios sin commitear (incluye archivos nuevos no agregados; los de .gitignore no cuentan)."""

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True,
                                 text=True, timeout=10, check=True)
            return out.stdout.strip()
        except Exception:  # noqa: BLE001 -- sin git o fuera de un repo: la corrida sigue sin ese dato
            return None

    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def sha256_lines(items: Iterable[str]) -> str:
    """Hash estable de una colección de strings (orden irrelevante)."""
    h = hashlib.sha256()
    for s in sorted(map(str, items)):
        h.update(s.encode("utf-8") + b"\n")
    return h.hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _metric_key(key: str) -> str:
    """'tar@far=0.001' -> 'tar_far_0_001' (nombres de métrica seguros para W&B)."""
    return re.sub(r"[^0-9A-Za-z_]+", "_", key).strip("_")


def _safe_artifact_name(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "-", name)


def check_image_source(source: str) -> str:
    """Devuelve la fuente normalizada si se puede subir a W&B; si no, PermissionError."""
    s = source.strip().lower()
    if any(b in s for b in IMAGE_SOURCES_BLOCKED):
        raise PermissionError(f"Las imágenes de '{source}' no se suben a W&B: son datos de participantes "
                              "(consentimiento limitado, almacenamiento en la UE). Loguear solo métricas e ids.")
    if s not in IMAGE_SOURCES_ALLOWED:
        raise PermissionError(f"Fuente '{source}' no habilitada para imágenes. Si es pública o sintética y su "
                              f"licencia lo permite, agregala a IMAGE_SOURCES_ALLOWED. Habilitadas: {sorted(IMAGE_SOURCES_ALLOWED)}")
    return s


def _to_uint8_rgb(img, bgr: bool) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype != np.uint8:  # acepta float en [0,1] o en [-1,1] (normalización de InsightFace)
        a = a.astype(np.float32)
        if a.min() < 0:
            a = (a + 1.0) / 2.0
        a = np.clip(a * 255.0 if a.max() <= 1.0 else a, 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):  # CHW (tensor de torch) -> HWC
        a = np.transpose(a, (1, 2, 0))
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, -1)
    return a[..., ::-1].copy() if bgr else a


def montage(images: Sequence[np.ndarray], cols: int = 8, pad: int = 2) -> np.ndarray:
    """Grilla de imágenes HWC uint8 del mismo tamaño (para ver de un vistazo si el alineado está bien)."""
    h, w = images[0].shape[:2]
    rows = int(np.ceil(len(images) / cols))
    out = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), 255, np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        out[pad + r * (h + pad):pad + r * (h + pad) + h, pad + c * (w + pad):pad + c * (w + pad) + w] = im
    return out


def _config_get(run, key: str, default=None):
    try:
        return run.config[key]
    except Exception:  # noqa: BLE001 -- la config de W&B puede fallar de varias formas; se usa el default
        return default


# ----------------------------------------------------------------------------- corrida
def init_run(config: Mapping[str, Any], *, name: str | None = None, group: str | None = None,
             job_type: str = "train", tags: Sequence[str] = (), enabled: bool = True,
             mode: str | None = None, entity: str | None = None, project: str | None = None,
             run_dir: str | None = None, run_id: str | None = None, resume: str | None = None):
    """Abre una corrida de W&B.

    entity y project salen de WANDB_ENTITY / WANDB_PROJECT (proyecto por defecto: face-recognition).
    No hay entity por defecto a propósito: la cuenta puede tener otro team como default y la
    corrida terminaría en el proyecto equivocado sin avisar. La API key la toma W&B de
    WANDB_API_KEY o de ~/.netrc; este código nunca la lee ni la guarda.

    enabled=False (flag --no-wandb) devuelve una corrida deshabilitada: las llamadas a log no hacen nada.
    mode: "online" (default), "offline" (se sube después con `wandb sync`) o "disabled".
    run_id + resume="allow": retoma la MISMA corrida de W&B tras un corte (scripts/train.py guarda el id en
    <out_dir>/wandb_run_id.txt). Así una corrida interrumpida por el reinicio de las 07:30 sigue siendo una sola curva.
    """
    import wandb

    mode = "disabled" if not enabled else (mode or os.environ.get("WANDB_MODE") or "online")
    entity = entity or os.environ.get("WANDB_ENTITY")
    project = project or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT
    if mode == "online" and not entity:
        raise RuntimeError(
            "Falta WANDB_ENTITY (team o usuario de W&B donde van las corridas). "
            "Definila en el entorno, p. ej. `export WANDB_ENTITY=watch-wizards`, o usá --no-wandb / WANDB_MODE=offline."
        )

    cfg = dict(config)
    cfg["git"] = git_info()
    if cfg["git"]["dirty"]:
        warnings.warn("El árbol de git tiene cambios sin commitear: el commit registrado en W&B no reproduce esta corrida.")

    run = wandb.init(entity=entity, project=project, name=name, group=group, job_type=job_type,
                     tags=list(tags), config=cfg, mode=mode, dir=run_dir, id=run_id, resume=resume)
    define_metrics(run)
    return run


def define_metrics(run) -> None:
    """Ejes y resúmenes: train/* contra `step`, el resto contra `epoch`; mejores valores en el summary."""
    run.define_metric("step")
    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="step")
    for split in ("val", "lfw", "webcam"):
        run.define_metric(f"{split}/*", step_metric="epoch")
    run.define_metric("val/eer", summary="min")
    run.define_metric("val/auc", summary="max")
    run.define_metric("lfw/acc", summary="max")
    run.define_metric("lfw/eer", summary="min")


def log_train(run, step: int, **metrics: float) -> None:
    """Métricas por step bajo `train/` (loss, lr, emb_norm, grad_norm...)."""
    run.log({"step": step, **{f"train/{k}": float(v) for k, v in metrics.items()}})


def preregister_tau(run, tau: float, target_far: float, source: str = "lfw") -> None:
    """Fija τ_LFW en la config. Si ya estaba con otro valor, W&B lanza un error (no se puede cambiar)."""
    run.config.update({"tau_lfw": float(tau), "tau_target_far": float(target_far), "tau_source": source})


# ----------------------------------------------------------------------------- métricas
def log_report(run, split: str, report: Mapping[str, Any], *, epoch: int | None = None,
               extra: Mapping[str, float] | None = None) -> None:
    """Loguea el dict de `verification_report` (más `extra`, p. ej. acc de LFW 10-fold) bajo `split/`.

    Para splits de ONCE_SPLITS (webcam) exige que τ esté preregistrado en la config, que el report
    se haya calculado con ese τ, y que no se evalúe dos veces en la misma corrida.
    """
    if split in ONCE_SPLITS:
        tau_cfg = _config_get(run, "tau_lfw")
        if tau_cfg is None:
            raise RuntimeError(f"Antes de evaluar '{split}' hay que llamar a preregister_tau(run, ...).")
        if "tau" not in report or not np.isclose(report["tau"], tau_cfg):
            raise ValueError(f"El report de '{split}' debe calcularse con tau_lfw={tau_cfg} (preregistrado).")
        key = (getattr(run, "id", "disabled"), split)
        if key in _once_seen:
            raise RuntimeError(f"'{split}' ya se evaluó en esta corrida: el test se usa una sola vez.")
        _once_seen.add(key)

    payload: dict[str, Any] = {}
    for k, v in {**report, **(extra or {})}.items():
        if isinstance(v, str):  # advertencias del tipo "tar@far_warning": al summary, no a la curva
            run.summary[f"{split}/{_metric_key(k)}"] = v
        elif isinstance(v, (int, float, np.floating, np.integer)):
            payload[f"{split}/{_metric_key(k)}"] = float(v)
    if epoch is not None:
        payload["epoch"] = epoch
    run.log(payload)


def log_curves(run, split: str, curves: tuple[np.ndarray, np.ndarray, np.ndarray], *,
               tau: float | None = None, epoch: int | None = None) -> None:
    """ROC (FAR vs TAR) y FAR/FRR vs umbral. `curves` es lo que devuelve faceid.train.verification.roc_points.

    Es una figura de curvas: no contiene imágenes de caras.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import wandb

    far, tar, thr = (np.asarray(a, dtype=float) for a in curves)
    fin = np.isfinite(thr)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(9, 3.6))
    a0.plot(np.clip(far, 1e-5, 1), tar)
    a0.set_xscale("log")
    a0.set_xlabel("FAR")
    a0.set_ylabel("TAR = 1 - FRR")
    a0.set_title(f"ROC · {split}")
    a1.plot(thr[fin], far[fin], label="FAR(τ)")
    a1.plot(thr[fin], (1 - tar)[fin], label="FRR(τ)")
    if tau is not None:
        a1.axvline(tau, color="k", ls="--", lw=1, label=f"τ={tau:.3f}")
    a1.set_xlabel("umbral τ (coseno)")
    a1.set_title(f"FAR/FRR vs τ · {split}")
    a1.legend()
    fig.tight_layout()
    payload: dict[str, Any] = {f"{split}/curves": wandb.Image(fig)}
    if epoch is not None:
        payload["epoch"] = epoch
    run.log(payload)
    plt.close(fig)


def log_face_samples(run, key: str, images: Sequence, *, source: str, labels: Sequence[str] | None = None,
                     bgr: bool = False, max_n: int = 64, cols: int = 8, epoch: int | None = None) -> int:
    """Muestras de un dataset de entrenamiento/evaluación: una grilla (`key/grid`) y una Table (`key/samples`).

    Sirve para el chequeo de sanidad previo al entrenamiento: un crop mal alineado (ojos fuera de la misma fila,
    cara espejada o rotada) se ve en la grilla antes de gastar horas de GPU.
    Solo para fuentes de IMAGE_SOURCES_ALLOWED (públicas o sintéticas); la webcam está bloqueada.
    `images`: HWC (uint8, o float en [0,1] o [-1,1]) o CHW; con cv2 pasar bgr=True.
    Devuelve la cantidad de imágenes subidas.
    """
    import wandb

    src = check_image_source(source)
    ims = [_to_uint8_rgb(im, bgr) for im in list(images)[:max_n]]
    labs = [str(l) for l in (labels or [""] * len(ims))][:len(ims)]
    table = wandb.Table(columns=["image", "label", "source", "index"])
    for k, (im, lab) in enumerate(zip(ims, labs)):
        table.add_data(wandb.Image(im), lab, src, k)
    caption = f"{src} · {len(ims)} muestras · {ims[0].shape[1]}x{ims[0].shape[0]}"
    payload: dict[str, Any] = {f"{key}/grid": wandb.Image(montage(ims, cols), caption=caption),
                               f"{key}/samples": table}
    if epoch is not None:
        payload["epoch"] = epoch
    run.log(payload)
    return len(ims)


def log_error_table(run, split: str, scores, labels, tau: float, ids_a: Sequence[str], ids_b: Sequence[str], *,
                    folds: Sequence[int] | None = None, max_rows: int = 500, name: str | None = None,
                    pair_images=None, image_source: str | None = None, bgr: bool = False,
                    max_image_rows: int = 100) -> int:
    """Tabla de pares mal clasificados a τ: falsas aceptaciones y falsos rechazos, los más graves primero.

    Columnas: id_a, id_b, label, score, tau, tipo (FA/FR), gravedad, fold. Sin rutas de archivo ni embeddings.
    En la webcam usar apodos como ids.

    Con `pair_images(i) -> (img_a, img_b)` e `image_source` habilitada (p. ej. "lfw") agrega las dos caras
    en las primeras `max_image_rows` filas, para ver *qué* confunde el modelo. Para la webcam no se puede.
    Devuelve la cantidad de errores totales (antes del tope).
    """
    import wandb

    with_images = pair_images is not None
    if with_images:
        if image_source is None:
            raise ValueError("pair_images requiere image_source (p. ej. 'lfw').")
        check_image_source(image_source)
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    accept = s >= tau
    err = np.nonzero(accept != y)[0]
    sev = np.abs(s[err] - tau)
    order = err[np.argsort(-sev)][:max_rows]
    cols = ["id_a", "id_b", "label", "score", "tau", "tipo", "gravedad", "fold"]
    table = wandb.Table(columns=cols + (["img_a", "img_b"] if with_images else []))
    for rank, i in enumerate(order):
        row = [str(ids_a[i]), str(ids_b[i]), int(y[i]), float(s[i]), float(tau),
               "FA" if accept[i] else "FR", float(abs(s[i] - tau)), -1 if folds is None else int(folds[i])]
        if with_images:
            if rank < max_image_rows:
                ia, ib = pair_images(int(i))
                row += [wandb.Image(_to_uint8_rgb(ia, bgr)), wandb.Image(_to_uint8_rgb(ib, bgr))]
            else:
                row += [None, None]
        table.add_data(*row)
    run.log({name or f"{split}/errors": table})
    run.summary[f"{split}/n_errors_at_tau"] = len(err)
    return len(err)


# ----------------------------------------------------------------------------- artifacts
def log_dataset_version(run, name: str, *, identities: Iterable[str], source: str, version: str, license: str,
                        splits: Mapping[str, Iterable[str]] | None = None, files: Sequence[str | Path] = (),
                        notes: str = ""):
    """Artifact `dataset` con un manifiesto: hashes y conteos, sin imágenes ni lista de identidades.

    El manifiesto es determinístico (sin fechas), así que la misma versión de datos produce el mismo
    artifact en todas las corridas. `files` (p. ej. pairs.txt) se registran por hash y tamaño, no se suben.
    """
    import wandb

    ids = list(identities)
    manifest: dict[str, Any] = {
        "source": source, "version": version, "license": license, "notes": notes,
        "n_identities": len(ids), "identities_sha256": sha256_lines(ids),
        "splits": {k: {"n": len(list(v)), "sha256": sha256_lines(v)} for k, v in (splits or {}).items()},
        "files": {Path(p).name: {"sha256": sha256_file(p), "bytes": Path(p).stat().st_size} for p in files},
    }
    art = wandb.Artifact(_safe_artifact_name(name), type="dataset",
                         description="Manifiesto de datos (hashes y conteos); no contiene imágenes.",
                         metadata={k: manifest[k] for k in ("source", "version", "license", "n_identities")})
    with art.new_file("manifest.json", mode="w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False)
    # W&B rechaza alias con '/' o ':' (p. ej. una versión "hf:org/dataset"); la versión completa queda en metadata
    run.log_artifact(art, aliases=[_safe_artifact_name(version)])
    return art


def log_checkpoint(run, path: str | Path, *, name: str | None = None, aliases: Sequence[str] = ("latest",),
                   metrics: Mapping[str, float] | None = None, model_io: Mapping[str, str] | None = None):
    """Artifact `model` con los pesos. Referenciarlo luego como `entidad/proyecto/<name>:vN` (README, demo).

    metadata: commit, métricas, τ_LFW y formato de entrada/salida (lo que necesita la demo).
    Los aliases se mueven a la versión nueva ("best" siempre apunta al último que lo pidió).
    """
    import wandb

    meta = {
        "git": git_info(), "metrics": dict(metrics or {}), "tau_lfw": _config_get(run, "tau_lfw"),
        **dict(MODEL_IO_DEFAULT if model_io is None else model_io),
    }
    nm = _safe_artifact_name(name or getattr(run, "name", None) or "model")
    art = wandb.Artifact(nm, type="model", metadata=meta)
    art.add_file(str(path))
    run.log_artifact(art, aliases=list(aliases))
    return art
