"""Evaluación preregistrada de un checkpoint sobre LFW por pares (lfw_eval.npz) con oclusiones de 0, 15, 30 y 45 %.

    uv run python scripts/eval_occlusion.py --model <ckpt|artifact> --lfw-v0 $FR_DATA/lfw112/lfw_eval.npz --out-dir <dir>

El npz sale de `scripts/prep_train_data.py lfw-pares`. Protocolo en docs/occlusion.md.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from faceid.train import data, engine, models, results, tracking
from faceid.train import verification as ver
from faceid.train.occlusion import apply_rectangle, rectangle


def paired_manifest(keys, percent):
    boxes = []
    for key in keys:
        seed = int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], "little")
        boxes.append(rectangle((112, 112), percent / 100, np.random.default_rng([seed, percent]))
                     if percent else (0, 0, 0, 0))
    return np.asarray(boxes, dtype=np.int16)


@torch.inference_mode()
def evaluate_probes(model, images, boxes, device, out, percent, example_rows):
    feats, intersection, union = [], 0, 0
    examples = []
    for start in range(0, len(images), 64):
        crops, masks = zip(*(apply_rectangle(im, box) for im, box in
                             zip(images[start:start+64], boxes[start:start+64])))
        x = data.to_tensor(np.stack(crops)).to(device)
        if hasattr(model, "decoder"):
            f, logits = model.features_and_mask(x, auxiliary=True)
            pred = (logits[:, 0] >= 0).cpu().numpy()
            target = np.stack(masks).astype(bool)
            intersection += np.count_nonzero(pred & target)
            union += np.count_nonzero(pred | target)
            for row in example_rows:
                i = row - start
                if 0 <= i < len(crops):
                    examples.append((crops[i], target[i], pred[i]))
        else:
            f = model(x)
        feats.append(f.float().cpu().numpy())
    if examples and percent == 30:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(examples), 3, figsize=(6, 2*len(examples)), squeeze=False)
        for row, views in zip(axes, examples):
            for ax, view, title in zip(row, views, ["Sonda", "Máscara real", "Predicción"]):
                if view.ndim == 2:
                    ax.imshow(view, cmap="gray", vmin=0, vmax=1)
                else:
                    ax.imshow(view)
                ax.set_title(title)
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "mascaras.png", dpi=160)
        plt.close(fig)
    return ver.l2n(np.concatenate(feats)), intersection / union if union else None


@torch.inference_mode()
def benchmark(model, crop, device):
    x = data.to_tensor(crop[None]).to(device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(50):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - start) * 1000 / 50
    return {"params": models.count_params(model), "latency_ms": ms,
            "peak_cuda_mib": torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--lfw-v0", required=True, type=Path, help="lfw_eval.npz: el del piloto v0 (BGR) o el de prep_train_data.py lfw-pares (RGB)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    device = engine.pick_device(a.device)
    model, cfg, _ = results.load_model(a.model, str(device))
    out = a.out_dir
    out.mkdir(exist_ok=True, parents=True)
    with np.load(a.lfw_v0) as store:
        images = store["images"]
        if "channel_order" not in store.files:  # el lfw_eval.npz del piloto v0 está en BGR; prep_train_data.py lfw-pares en RGB
            images = images[..., ::-1].copy()
        keys, ia, ib, y, folds = (store[k] for k in ("keys", "ia", "ib", "label", "fold"))
    if not images.any(axis=(1, 2, 3)).all():
        raise ValueError("El store v0 contiene detecciones fallidas; verificar cobertura antes de comparar")
    digest = tracking.sha256_file(a.lfw_v0)
    info = {"model_ref": a.model, "source_sha256": digest, "seed": cfg["run"]["seed"],
            "variant": cfg["run"]["plan_id"], "primary_percent": 30, "benchmark": benchmark(model, images[0], device)}
    if Path(a.model).is_file():
        info["checkpoint_sha256"] = tracking.sha256_file(a.model)
    run = tracking.init_run(info, group=cfg["run"]["group"], name="eval-occ-"+cfg["run"]["name"],
                            job_type="eval", enabled=not a.no_wandb)
    if not a.no_wandb and not Path(a.model).exists():
        run.use_artifact(a.model)
    try:
        clean = ver.l2n(engine.embed(model, images, device))
        tau = None
        metrics = {}
        example_rows = np.unique(ib)[:3]
        for percent in (0, 15, 30, 45):
            boxes = paired_manifest(keys, percent)
            if percent:
                probes, iou = evaluate_probes(model, images, boxes, device, out, percent, example_rows)
            else:
                probes, iou = clean, None
            scores = (clean[ia] * probes[ib]).sum(axis=1)
            if percent == 0:
                tau = float(ver.threshold_at_far(scores, y, 1e-3))
                tracking.preregister_tau(run, tau, 1e-3)
                (out / "tau.json").write_text(json.dumps({**info, "tau": tau}))
            rep = ver.verification_report(scores, y, tau=tau)
            rep["tar@tau"] = 1 - rep["frr@tau"]
            if iou is not None:
                rep["mask_iou"] = iou
            tracking.log_report(run, f"occ_{percent}", rep)
            metrics[percent] = rep
            np.savez_compressed(out / f"scores_{percent}.npz", scores=scores, labels=y, folds=folds,
                                left=keys[ia], right=keys[ib], keys=keys, boxes=boxes)
        (out / "metrics.json").write_text(json.dumps({**info, "tau": tau, "metrics": metrics}, indent=2))
    finally:
        run.finish()


if __name__ == "__main__":
    main()
