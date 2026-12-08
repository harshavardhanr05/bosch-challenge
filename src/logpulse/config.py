"""Config loading. The config_hash covers every parameter, so changing any value starts a new run (SRS 12.1)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | None = None) -> dict:
    p = Path(path or os.environ.get("LOGPULSE_CONFIG", "config/bgl.yaml"))
    if not p.is_absolute():
        p = ROOT / p
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["config_hash"] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    cfg["_config_path"] = str(p)
    return cfg


def _dir(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def proc(cfg: dict) -> Path:
    return _dir(cfg, "processed")


def reports(cfg: dict) -> Path:
    return _dir(cfg, "reports")


def figures(cfg: dict) -> Path:
    return _dir(cfg, "figures")


def raw_path(cfg: dict) -> Path:
    p = Path(cfg["dataset"]["raw_path"])
    return p if p.is_absolute() else ROOT / p
