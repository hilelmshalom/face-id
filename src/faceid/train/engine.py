"""Loop de entrenamiento: una sola implementación para todas las corridas del plan (S, T, A, T2x, Am, D).

Qué cambia entre corridas: solo la config (backbone, pérdida, datos, épocas). Qué NO cambia: este loop,
la validación por identidad, la normalización de píxeles y la forma de registrar en W&B. Eso es lo que
hace comparables las corridas (y lo que el paper tiene que poder afirmar).

Por época:
    1. entrenar sobre las identidades de train (AMP en GPU; la cabeza calcula el margen en fp32)
    2. validar: embeddings de las identidades de VALIDACIÓN de CASIA -> pares -> verification_report -> val/*
    3. guardar last.pt (para retomar: el lab reinicia procesos a las 07:30 de cada día hábil) y best.pt (mínimo val/eer)
Al final: best.pt como Artifact `model` en W&B (lo que leen los notebooks y la demo).

LFW NO se usa acá para elegir nada: se evalúa aparte con scripts/eval_lfw.py (sanidad + τ_LFW).
"""
from __future__ import annotations

import math
import random
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import data as fdata
from . import tracking
from . import verification as ver
from .losses import PKSampler, build_head
from .models import count_params, get_backbone


# ----------------------------------------------------------------------------- utilidades
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


@torch.no_grad()
def embed(model: torch.nn.Module, images: np.ndarray, device: torch.device, batch_size: int = 256,
          flip_tta: bool = False) -> np.ndarray:
    """Embeddings SIN normalizar (N, d) de un arreglo de crops uint8 NHWC (memmap o ndarray).

    flip_tta=True suma f(x) + f(flip(x)): es una de las ablaciones de inferencia gratis (diseño v2, §5).
    """
    was_training = model.training
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        x = fdata.to_tensor(np.asarray(images[i:i + batch_size])).to(device, non_blocking=True)
        f = model(x).float()
        if flip_tta:
            f = f + model(torch.flip(x, dims=[3])).float()
        out.append(f.cpu().numpy())
    model.train(was_training)
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def pair_scores(feats_raw: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """cos(f̂_a, f̂_b) para cada par (i_a, i_b, same, fold). Devuelve (scores, labels, folds)."""
    f = ver.l2n(feats_raw)
    s = (f[pairs[:, 0]] * f[pairs[:, 1]]).sum(1)
    return s, pairs[:, 2].astype(int), pairs[:, 3].astype(int)


def lr_lambda(total_steps: int, warmup_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    return f


def _loader(ds: fdata.CropDataset, cfg: Mapping[str, Any], device: torch.device, seed: int):
    t, d, lc = cfg["train"], cfg["data"], cfg["loss"]
    common = {"num_workers": d.get("num_workers", 0), "pin_memory": device.type == "cuda",
              "persistent_workers": d.get("num_workers", 0) > 0 and not ds.occlusion}
    if lc["kind"] == "triplet":
        sampler = PKSampler(ds.targets, P=lc.get("P", 64), K=lc.get("K", 4), seed=seed)
        return DataLoader(ds, batch_sampler=sampler, **common), sampler
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=t["batch_size"], shuffle=True, drop_last=True, generator=g, **common), None


def _head_kwargs(lc: Mapping[str, Any]) -> dict[str, Any]:
    if lc["kind"] == "triplet":
        return {"margin": lc.get("margin", 0.2)}
    return {k: lc[k] for k in ("s", "m", "h", "t_alpha", "l_a", "u_a", "l_m", "u_m", "lambda_g", "o_max") if lc.get(k) is not None}


# ----------------------------------------------------------------------------- checkpoints
def save_checkpoint(path: Path, **state) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atómico: si el proceso muere a mitad de escritura, last.pt anterior sigue sano


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


# ----------------------------------------------------------------------------- fit
def fit(cfg: dict[str, Any], run, out_dir: str | Path, resume: bool = True) -> dict[str, Any]:
    """Entrena según `cfg` y registra todo en `run` (de tracking.init_run). Devuelve el resumen final."""
    out_dir = Path(out_dir)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    seed = int(cfg["run"]["seed"])
    seed_everything(seed)
    device = pick_device(cfg["train"].get("device", "auto"))

    # ---- datos
    D = fdata.build(cfg)
    store, train_ds = D["store"], D["train_ds"]
    # val_pairs indexa el subconjunto en el orden de val_idx. Se copia a RAM (~2 % de CASIA ≈ cientos de MB [E]).
    val_images = np.asarray(store.images[D["val_idx"]])
    loader, pk = _loader(train_ds, cfg, device, seed)

    # ---- modelo, cabeza, optimizador
    lc, t = cfg["loss"], cfg["train"]
    use_amp = bool(t.get("amp", True)) and device.type == "cuda"
    # amp tiene que llegar al backbone: los de arcface_torch apagan el autocast externo si fp16=False (models.py)
    model = get_backbone(cfg["model"]["backbone"], cfg["model"].get("emb_dim", 512), amp=use_amp).to(device)
    head = build_head(lc["kind"], emb_dim=cfg["model"].get("emb_dim", 512), n_classes=D["n_classes"],
                      **_head_kwargs(lc)).to(device)
    params = list(model.parameters()) + list(head.parameters())  # la cabeza también aprende
    if t.get("optimizer", "sgd") == "adamw":  # ConvNeXt se entrena con AdamW: con SGD lr=0,1 y LayerNorm suele divergir
        opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t.get("weight_decay", 0.05))
    else:
        opt = torch.optim.SGD(params, lr=t["lr"], momentum=t.get("momentum", 0.9), weight_decay=t.get("weight_decay", 5e-4))
    steps_per_epoch = len(loader)
    total = t["epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, int(t.get("warmup_epochs", 1) * steps_per_epoch)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, step, best = 0, 0, {"val/eer": float("inf"), "epoch": -1}
    last = out_dir / "ckpt" / "last.pt"
    if resume and last.exists():
        ck = load_checkpoint(last, device)
        model.load_state_dict(ck["backbone"]); head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
        print(f"[fit] retomando desde {last} (época {start_epoch}, step {step})", flush=True)

    # ---- metadatos de la corrida (solo la primera vez)
    if start_epoch == 0:
        meta = store.meta
        run.summary["model/n_params"] = count_params(model)
        run.summary["data/n_train_ids"], run.summary["data/n_val_ids"] = D["n_classes"], len(np.unique(store.labels[D["val_idx"]]))
        tracking.log_dataset_version(
            run, f"{meta.get('source', 'data')}-crops", identities=[str(c) for c in np.unique(store.labels)],
            source=meta.get("source", "?"), version=str(meta.get("version", "?")), license=meta.get("license", "?"),
            splits={"train": [str(c) for c in np.unique(store.labels[D["train_idx"]])],
                    "val": [str(c) for c in np.unique(store.labels[D["val_idx"]])]},
            notes=f"split_seed={cfg['data'].get('split_seed', 0)} val_frac={cfg['data'].get('val_frac', 0.02)}")
        if cfg.get("wandb", {}).get("log_samples", True):
            try:  # grilla de crops: el chequeo de alineado más barato (solo fuentes públicas/sintéticas)
                k = D["train_idx"][:32]
                tracking.log_face_samples(run, "train", [store.images[i] for i in k],
                                          labels=[str(store.labels[i]) for i in k], source=meta.get("source", "?"))
            except PermissionError as e:
                warnings.warn(f"no se suben muestras: {e}")

    # ---- loop
    log_every = int(t.get("log_every", 50))
    clip = float(t.get("grad_clip", 5.0))
    warm = int(t.get("margin_warmup_epochs", 0))
    for ep in range(start_epoch, t["epochs"]):
        model.train(); head.train()
        if warm:  # m sube lineal de 0 al de la config en `warm` épocas: ConvNeXt no aprende con m=0,5 desde el inicio
            head.set_margin(lc["m"] * min(1.0, ep / warm))
            run.log({"epoch": ep, "train/margin": head.m})
        if pk is not None:
            pk.set_epoch(ep)
        t0, n_img = time.time(), 0
        if train_ds.occlusion:
            train_ds.epoch = ep
            if loader.generator is not None:  # triplet usa PKSampler (batch_sampler), sin generator
                loader.generator.manual_seed(seed + ep)
        for x, y, *masks in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                mask_logits = None
                if hasattr(model, "decoder"):
                    emb, mask_logits = model.features_and_mask(x, auxiliary=True)
                else:
                    emb = model(x)
            if lc["kind"] == "arcface_occ":  # el margen de cada foto depende de su fracción tapada
                occ = masks[0].to(device, dtype=torch.float32).mean(dim=(1, 2, 3)) if masks else None
                loss = head.loss(emb.float(), y, occ)
            else:
                loss = head.loss(emb.float(), y)  # margen en fp32
            if mask_logits is not None:
                if not masks:
                    raise ValueError("El decoder requiere data.occlusion=true")
                mask_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    mask_logits.float(), masks[0].to(device, dtype=torch.float32))
                if step % log_every == 0:
                    run.log({"train/mask_bce": mask_loss.item(), "train/id_loss": loss.item(), "step": step})
                loss = loss + mask_loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, clip)
            scaler.step(opt); scaler.update(); sched.step()
            n_img += len(y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss no finita en step {step} (revisar lr, AMP, etiquetas)")
            if step % log_every == 0:
                extra = getattr(head, "last_stats", {}) or {}
                tracking.log_train(run, step, loss=loss.item(), lr=opt.param_groups[0]["lr"],
                                   emb_norm=emb.detach().float().norm(dim=1).mean().item(), grad_norm=float(gn),
                                   **{k: v for k, v in extra.items()})
            step += 1
        dt = time.time() - t0
        # img/s con el dataloader real: el cronograma se recalibra con esto (diseño v2, §2a)
        run.log({"epoch": ep, "train/img_per_s": n_img / max(dt, 1e-9), "train/epoch_min": dt / 60})

        # ---- validación por identidad
        # MBF sin wrapper activa autocast internamente aun en eval(). Seleccionar
        # los cuatro checkpoints con la misma precisión que load_backbone/LFW.
        base = getattr(model, "base", model)
        restore_fp16 = train_ds.occlusion and getattr(base, "fp16", False)
        if restore_fp16:
            base.fp16 = False
        try:
            feats = embed(model, val_images, device, flip_tta=cfg.get("eval", {}).get("flip_tta", False))
        finally:
            if restore_fp16:
                base.fp16 = True
        s, yv, _ = pair_scores(feats, D["val_pairs"])
        rep = ver.verification_report(s, yv, fars=tuple(cfg.get("eval", {}).get("fars", (1e-3, 1e-2))))
        tracking.log_report(run, "val", rep, epoch=ep)
        print(f"[fit] ep {ep} loss {loss.item():.3f} val/eer {rep['eer']:.4f} auc {rep['auc']:.4f} "
              f"{n_img / max(dt, 1e-9):.0f} img/s", flush=True)

        state = {"backbone": model.state_dict(), "config": cfg, "epoch": ep, "step": step,
                 "metrics": {f"val/{k}": v for k, v in rep.items() if isinstance(v, (int, float))}}
        if rep["eer"] < best["val/eer"]:
            best = {"val/eer": float(rep["eer"]), "val/auc": float(rep["auc"]), "epoch": ep}
            save_checkpoint(out_dir / "ckpt" / "best.pt", **state)
            run.summary["best/epoch"] = ep
        save_checkpoint(last, **state, head=head.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), best=best)

    # ---- artifact del modelo (la cabeza se descarta: solo existe en train)
    best_path = out_dir / "ckpt" / "best.pt"
    if best_path.exists():
        tracking.log_checkpoint(run, best_path, name=getattr(run, "name", None) or cfg["run"].get("name"),
                                aliases=["latest", "best"], metrics={k: v for k, v in best.items() if k != "epoch"})
    return {"best": best, "steps": step, "out_dir": str(out_dir)}
