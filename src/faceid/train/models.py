"""Backbones: imagen alineada 112x112 -> embedding f en R^d (d = 512, variable controlada).

- `tiny`: CNN plana de 4 bloques (sin residuales). Sirve para el smoke test (CPU, segundos) y, en CASIA
  (`cnn4_arcface.yaml`), como piso del eje de profundidad.
- `mbf`, `r18`, `r50`: implementaciones canónicas de InsightFace (`recognition/arcface_torch/backbones`),
  vía `get_model(name, num_features=d)` [C]. No se reescriben: se importan de un clon de InsightFace
  apuntado por FR_ARCFACE_TORCH (p. ej. /scratch/hsalomon/fr/insightface/recognition/arcface_torch).
  TODO(P1, AGENTS.md): decidir si se vendorean esos archivos en `src/faceid/train/backbones/` (licencia del código de
  InsightFace [C, verificar]) para no depender de una variable de entorno.
- `convnext_t`: ConvNeXt-Tiny de torchvision con stem de stride 2 (ver `convnext_tiny_112`).
- `mbf_attention`, `mbf_aux`, `mbf_gated`: MobileFaceNet con autoatención, decoder de máscara auxiliar o máscara
  activa (variantes B, C y D del estudio de oclusión, `occlusion_models.py`).

El backbone devuelve el embedding SIN normalizar: la normalización L2 se hace al comparar, y ‖f‖ se
guarda porque Norm Pooling y el análisis de calidad la usan.
"""
from __future__ import annotations

import os
import sys
from itertools import pairwise
from pathlib import Path

import torch
from torch import nn

ARCFACE_TORCH_NAMES = ("mbf", "r18", "r34", "r50", "r100")
OCCLUSION_MBF_NAMES = ("mbf_attention", "mbf_aux", "mbf_gated")


class TinyNet(nn.Module):
    """CNN mínima para el smoke (112 -> 7 con 4 strides de 2)."""

    def __init__(self, emb_dim: int = 512, width: int = 32):
        super().__init__()
        chans = [3, width, 2 * width, 4 * width, 8 * width]
        layers = []
        for cin, cout in pairwise(chans):
            layers += [nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout), nn.PReLU(cout)]
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(chans[-1], emb_dim)
        self.bn = nn.BatchNorm1d(emb_dim)  # como el "features" BN de arcface_torch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.fc(self.pool(self.body(x)).flatten(1)))


def convnext_tiny_112(emb_dim: int = 512) -> nn.Module:
    """ConvNeXt-Tiny de torchvision (sin pesos preentrenados) adaptada a caras de 112x112.

    El stem original (patchify 4x4, stride 4) deja 3x3 al final con 112 px. Con stride 2 las etapas quedan en
    56 -> 28 -> 14 -> 7, la misma grilla final que las IResNet de InsightFace (y el costo de ConvNeXt-T a 224 px).
    Cabeza de embedding como arcface_torch: pooling global -> LayerNorm -> Linear(768, d) -> BatchNorm1d.
    """
    from torchvision.models import convnext_tiny

    m = convnext_tiny()
    m.features[0][0] = nn.Conv2d(3, 96, kernel_size=4, stride=2, padding=1)
    m.classifier[2] = nn.Linear(768, emb_dim)
    m.classifier.append(nn.BatchNorm1d(emb_dim))
    return m


def _import_arcface_torch():
    d = os.environ.get("FR_ARCFACE_TORCH")
    if not d or not Path(d, "backbones").is_dir():
        raise RuntimeError(
            "Para mbf/r18 definí FR_ARCFACE_TORCH con la carpeta recognition/arcface_torch de un clon de "
            "https://github.com/deepinsight/insightface (ver docs/corridas.md). Para probar el pipeline usá backbone=tiny."
        )
    if d not in sys.path:
        sys.path.insert(0, d)
    from backbones import get_model  # type: ignore

    return get_model


def get_backbone(name: str, emb_dim: int = 512, amp: bool = False, **kw) -> nn.Module:
    """`amp` tiene que coincidir con el AMP del engine (train.amp en CUDA).

    Los backbones de arcface_torch envuelven su forward en `torch.cuda.amp.autocast(self.fp16)`. Con fp16=False
    ese bloque APAGA el autocast del engine y la red entera corre en fp32 sin avisar: en la validación de
    train.py en el lab (2026-11-19) eso bajó el throughput de MobileFaceNet de ~4.000 a 2.264 img/s y subió la
    VRAM de 8,6 a 13,5 GB. Con fp16=amp el autocast interno coincide con el externo; la salida igual es fp32
    (el backbone hace `x.float()` antes de la capa final). `tiny` no usa autocast propio y lo ignora.
    """
    name = name.lower()
    if name == "tiny":
        return TinyNet(emb_dim, **kw)
    if name == "convnext_t":
        return convnext_tiny_112(emb_dim)
    if name in ARCFACE_TORCH_NAMES:
        get_model = _import_arcface_torch()
        return get_model(name, num_features=emb_dim, fp16=bool(amp), **kw)
    if name in OCCLUSION_MBF_NAMES:  # variantes B/C/D del estudio de oclusión (docs/occlusion.md)
        from .occlusion_models import OcclusionMBF
        return OcclusionMBF(get_backbone("mbf", emb_dim, amp=amp, **kw), name.removeprefix("mbf_"))
    raise ValueError(f"backbone desconocido: {name!r} (opciones: tiny, convnext_t, "
                     f"{', '.join(ARCFACE_TORCH_NAMES + OCCLUSION_MBF_NAMES)})")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_backbone(ckpt_path: str | Path, map_location: str = "cpu") -> tuple[nn.Module, dict]:
    """Reconstruye el backbone desde un checkpoint de `engine` (best.pt / last.pt). Devuelve (modelo en eval, config)."""
    ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    cfg = ck["config"]
    model = get_backbone(cfg["model"]["backbone"], cfg["model"].get("emb_dim", 512))
    model.load_state_dict(ck["backbone"])
    return model.eval(), cfg
