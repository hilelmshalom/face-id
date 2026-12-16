import os
from pathlib import Path

import numpy as np
import pytest
import torch

from faceid.train import config, models
from faceid.train.occlusion import training_crop


def test_paired_flips_and_seeds():
    blank = np.zeros((112, 112, 3), np.uint8)
    for row in range(16):
        crop, mask = training_crop(blank, row, 2, 42, 0)
        flipped, fm = training_crop(blank, row, 2, 42, 1)
        np.testing.assert_array_equal(crop[:, ::-1], flipped)
        np.testing.assert_array_equal(mask[:, ::-1], fm)
        np.testing.assert_array_equal(mask, crop[..., 0] == 127)
        assert mask.mean() == 0 or .095 <= mask.mean() <= .405


@pytest.mark.parametrize("letter", list("abcd"))
def test_real_backbone_roundtrip_and_gradients(letter, tmp_path):
    if not os.environ.get("FR_ARCFACE_TORCH"):
        pytest.skip("requiere FR_ARCFACE_TORCH (clon de InsightFace arcface_torch)")
    cfg = config.load_config(Path(__file__).parents[1] / f"configs/occ_{letter}.yaml")
    name = cfg["model"]["backbone"]
    model = models.get_backbone(name)
    x = torch.randn(2, 3, 112, 112)
    if hasattr(model, "decoder"):
        f, logits = model.features_and_mask(x, True)
        assert logits.shape == (2, 1, 112, 112)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
        f[:, 0].square().mean().backward(retain_graph=True)
        has_id_gradient = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.decoder.parameters())
        assert bool(has_id_gradient) == (letter == "d")
        loss.backward()
        assert model.decoder.logits.weight.grad.abs().sum() > 0
    else:
        f = model(x)
        f.square().mean().backward()
        if letter == "b":
            assert model.attention.self_attn.in_proj_weight.grad.abs().sum() > 0
    assert f.shape == (2, 512)
    model.eval()
    ck = tmp_path / "best.pt"
    torch.save({"backbone": model.state_dict(), "config": cfg}, ck)
    restored, _ = models.load_backbone(ck)
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model(x))
