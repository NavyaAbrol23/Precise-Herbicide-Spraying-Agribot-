"""Config loading. Paths in the YAML are resolved relative to the project root."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(p: str | Path | None) -> Path | None:
    if p is None or p == "":
        return None
    p = Path(p).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path = "configs/pipeline.yaml", overrides: dict | None = None) -> dict[str, Any]:
    cfg_path = resolve_path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg
