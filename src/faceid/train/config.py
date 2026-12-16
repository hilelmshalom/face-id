"""Configs YAML con herencia y overrides desde la línea de comandos.

Intuición: cada corrida del plan (S, T, A, T2x, Am, D) es una config chica que hereda de `base.yaml`
y cambia 2 o 3 claves. Así la diferencia entre dos corridas se lee en el diff del YAML, y W&B guarda
la config *resuelta* (ya mergeada), que es lo que de verdad corrió.

    cfg = load_config("configs/mbf_arcface.yaml", overrides=["train.lr=0.05", "run.seed=1"])
    cfg["loss"]["m"]          # dict anidado común y corriente

Herencia: la clave `base:` (ruta relativa al YAML que la declara, o lista de rutas) se carga primero
y después se pisa con el contenido del archivo. Los dicts se mergean en profundidad; listas y escalares
se reemplazan.
"""
from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml


def deep_merge(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(a))
    for k, v in b.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path: Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"herencia circular de configs: {' -> '.join(map(str, _seen + (path,)))}")
    data = yaml.safe_load(path.read_text()) or {}
    bases = data.pop("base", None)
    if bases is None:
        return data
    merged: dict[str, Any] = {}
    for b in [bases] if isinstance(bases, str) else bases:
        merged = deep_merge(merged, _load_yaml(path.parent / b, _seen + (path,)))
    return deep_merge(merged, data)


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise KeyError(f"'{dotted}': '{k}' no es una sección")
    node[keys[-1]] = value


def get_by_path(cfg: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for k in dotted.split("."):
        if not isinstance(node, Mapping) or k not in node:
            return default
        node = node[k]
    return node


def parse_overrides(overrides: Iterable[str]) -> list[tuple[str, Any]]:
    """['train.lr=0.05', 'run.tags=[a,b]'] -> [('train.lr', 0.05), ('run.tags', ['a','b'])] (valores en YAML)."""
    out = []
    for item in overrides:
        item = item.lstrip("-")  # tolera --train.lr=0.05 (sweeps de W&B)
        if "=" not in item:
            raise ValueError(f"override sin '=': {item!r} (formato: seccion.clave=valor)")
        k, v = item.split("=", 1)
        out.append((k.strip(), yaml.safe_load(v)))
    return out


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    cfg = _load_yaml(Path(path))
    for k, v in parse_overrides(overrides):
        set_by_path(cfg, k, v)
    cfg.setdefault("meta", {})["config_path"] = str(path)
    return cfg


def dump_config(cfg: Mapping[str, Any], path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(dict(cfg), sort_keys=False, allow_unicode=True))
