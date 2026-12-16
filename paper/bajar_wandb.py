"""Baja de W&B lo que no tiene scores en disco (AdaFace, MagFace, ConvNeXt, baja resolución) a datos/wandb_lfw.json."""
import json
from pathlib import Path

import wandb

out = {}
runs = wandb.Api(timeout=60).runs("watch-wizards/face-recognition", per_page=100, filters={
    "jobType": "eval", "display_name": {"$regex": "^eval-(mbf-(adaface|magface|arcface|softmax|triplet|cosface)-afin|convnext)"}})
for r in runs:
    s = {k: v for k, v in r.summary._json_dict.items() if isinstance(v, (int, float)) and not k.startswith("_")}
    out.setdefault(r.name, []).append({"id": r.id, "creada": r.created_at, "estado": r.state, "metricas": s})
Path(__file__).with_name("datos").joinpath("wandb_lfw.json").write_text(json.dumps(out, indent=1, sort_keys=True))
for k, v in sorted(out.items()):
    print(k, len(v), sorted(v[0]["metricas"])[:40] if "adaface" in k and "s0" in k else "")
