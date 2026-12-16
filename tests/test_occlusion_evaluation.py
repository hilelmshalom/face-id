"""Smoke end-to-end de evaluación y de los contrastes, sin mirar LFW."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_occlusion
import report_occlusion

from faceid.train.models import TinyNet
from faceid.train.verification import far_frr_at


def test_clean_threshold_and_paired_report(tmp_path, monkeypatch):
    rng = np.random.default_rng(9)
    keys = np.array([f"id{i//2}/{i}.jpg" for i in range(12)])
    labels = np.tile([1, 0], 6)
    ia = np.repeat(np.arange(0, 12, 2), 2)
    ib = (ia + np.where(labels, 1, 2)) % len(keys)
    images = rng.integers(0, 256, size=(12, 112, 112, 3), dtype=np.uint8)
    source = tmp_path / "pairs.npz"
    np.savez(source, keys=keys, images=images, label=labels, ia=ia, ib=ib, fold=np.arange(12)%2)
    ck = tmp_path / "tiny.pt"
    torch.save({"backbone": TinyNet().state_dict(),
                "config": {"model": {"backbone": "tiny"}, "run": {"seed": 0, "name": "test",
                           "plan_id": "OCC-A", "group": "test"}}}, ck)
    out = tmp_path / "eval"
    monkeypatch.setattr(sys, "argv", ["eval_occlusion", "--model", str(ck), "--lfw-v0", str(source),
                        "--device", "cpu", "--no-wandb", "--out-dir", str(out)])
    eval_occlusion.main()
    metrics = json.loads((out / "metrics.json").read_text())
    tau = json.loads((out / "tau.json").read_text())["tau"]
    assert metrics["tau"] == tau
    for pct in (0, 15, 30, 45):
        scores = np.load(out / f"scores_{pct}.npz")
        far, frr = far_frr_at(scores["scores"], labels, tau)
        assert metrics["metrics"][str(pct)]["far@tau"] == far
        assert metrics["metrics"][str(pct)]["tar@tau"] == 1-frr
    paths = [out / "scores_30.npz"] * 3
    delta = report_occlusion.paired_deltas(paths, paths, 10)
    assert all(v == 0 for v in delta.values())
    with pytest.raises(ValueError, match="máscaras"):
        report_occlusion.paired_deltas(paths, [out / "scores_15.npz"] * 3, 10)
