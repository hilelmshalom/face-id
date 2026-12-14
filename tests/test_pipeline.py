"""Tests rápidos (CPU, sin W&B): que el pipeline de entrenamiento no se rompa de punta a punta."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from faceid.train import config as fconfig
from faceid.train import data as fdata
from faceid.train.losses import build_head

ROOT = Path(__file__).resolve().parents[1]


def test_config_inheritance_and_overrides():
    cfg = fconfig.load_config(ROOT / "configs/mbf_arcface_m020.yaml", ["run.seed=2", "train.lr=0.01"])
    assert cfg["loss"]["kind"] == "arcface" and cfg["loss"]["m"] == 0.2   # hereda de mbf_arcface -> base
    assert cfg["run"]["seed"] == 2 and cfg["train"]["lr"] == 0.01
    assert cfg["run"]["variant"] == "m020" and cfg["train"]["epochs"] == 20


@pytest.mark.parametrize("name", sorted(p.name for p in (ROOT / "configs").glob("*.yaml") if p.name != "base.yaml"))
def test_all_configs_load(name):
    cfg = fconfig.load_config(ROOT / "configs" / name)
    assert cfg["loss"]["kind"] in ("softmax", "cosface", "arcface", "arcface_occ", "adaface", "magface", "triplet")


def test_split_is_by_identity():
    labels = np.repeat(np.arange(50), 5)
    tr, va, lm = fdata.split_by_identity(labels, val_frac=0.2, seed=0, min_val_ids=5)
    assert not set(labels[tr]) & set(labels[va])
    assert sorted(lm.values()) == list(range(len(lm)))


def test_pairs_balanced():
    labels = np.repeat(np.arange(20), 4)
    P = fdata.make_pairs(labels, n_pairs=400, n_folds=10)
    assert P[:, 2].sum() == len(P) // 2
    assert (labels[P[P[:, 2] == 1, 0]] == labels[P[P[:, 2] == 1, 1]]).all()
    assert (labels[P[P[:, 2] == 0, 0]] != labels[P[P[:, 2] == 0, 1]]).all()


def test_arcface_initial_loss_matches_formula():
    """L0 ≈ s·sin m + log C + s²/2d con pesos aleatorios."""
    torch.manual_seed(0)
    C, d, s, m = 1000, 512, 64.0, 0.5
    head = build_head("arcface", emb_dim=d, n_classes=C, s=s, m=m)
    loss = head.loss(torch.randn(512, d), torch.randint(0, C, (512,))).item()
    expected = s * math.sin(m) + math.log(C) + s * s / (2 * d)
    assert abs(loss - expected) / expected < 0.1, (loss, expected)


@pytest.mark.parametrize("override", [[], ["loss.kind=arcface_occ", "data.occlusion=true"]])
def test_train_smoke(tmp_path, override):
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--config", str(ROOT / "configs/smoke_synth.yaml"),
                        "--no-wandb", "--out-dir", str(out), "train.epochs=1", *override], capture_output=True, text=True, timeout=600, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (out / "ckpt" / "best.pt").exists() and (out / "ckpt" / "last.pt").exists()
    from faceid.train.models import load_backbone
    model, _ = load_backbone(out / "ckpt" / "best.pt")
    assert model(torch.randn(2, 3, 112, 112)).shape == (2, 512)
