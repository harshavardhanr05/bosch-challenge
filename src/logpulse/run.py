"""Idempotent Day 1 runner (SRS 12.1, FR-D1-26).

    python -m logpulse.run day1            # every step in order, skipping finished ones
    python -m logpulse.run detect evaluate # named steps only
    python -m logpulse.run day1 --force    # recompute everything

A step is skipped when all its outputs exist and the manifest of the current config_hash lists it.
The run id is the config hash: runs/<config_hash>/manifest.json records inputs, outputs, timings and peak RAM.
"""
from __future__ import annotations

import importlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from logpulse.config import ROOT, _dir, load_config, proc, raw_path, reports

# step -> outputs. "r:" prefix = reports/ folder, otherwise data/processed/.
OUT: dict[str, list[str]] = {
    "ingest": ["bgl_parsed.parquet", "bgl_labels.parquet", "parse_errors.parquet"],
    "templates": ["bgl_structured.parquet", "templates.parquet", "drain3_state.bin", "r:keyword_flags.md"],
    "export_csv": ["csv/bgl_structured_labeled.csv", "csv/templates.csv"],
    "timeline": ["timeline_5m.parquet"],
    "features": ["window_features_5m.parquet", "window_features_1m.parquet", "template_counts_5m.parquet"],
    "baselines": ["baselines_5m.parquet"],
    "onsets": ["onsets.parquet", "r:onset_gate.md"],
    "explore": ["profile.json", "schema.json", "explore/lines_per_day.parquet", "explore/trends_daily.parquet", "r:figures/01_lines_per_day.png", "r:figures/11_trends.png"],
    "precursors": ["precursors.parquet", "leaky_templates.json", "event_categories.parquet"],
    "keyevents": ["key_events.parquet"],
    "detect": ["anomalies.parquet"],
    "evaluate": ["eval_day1.json", "r:figures/09_early_warning.png"],
    "tune": ["eval_day1_tuned.json"],
    "findings": ["findings.json", "affected_entities.parquet", "r:findings.md", "r:findings.json", "r:cases.md", "r:spikes.md"],
}
DAY1 = list(OUT)


def _path(cfg: dict, o: str) -> Path:
    return reports(cfg) / o[2:] if o.startswith("r:") else proc(cfg) / o


def _peak_rss_mb() -> float | None:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)
    except Exception:
        return None


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def main(steps: list[str], force: bool = False) -> None:
    for s_ in (sys.stdout, sys.stderr):
        try:
            s_.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    cfg = load_config()
    run_dir = _dir(cfg, "runs") / cfg["config_hash"]
    run_dir.mkdir(parents=True, exist_ok=True)
    mf = run_dir / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else {}
    man.setdefault("_meta", {})
    man["_meta"].update({"config_hash": cfg["config_hash"], "config_path": cfg["_config_path"], "raw_path": str(raw_path(cfg)),
                         "python": platform.python_version(), "git_commit": _git_commit()})
    todo = DAY1 if steps in ([], ["day1"]) else steps
    t_all = time.time()
    for s in todo:
        if s not in OUT:
            raise SystemExit(f"unknown step {s!r}; choose from {DAY1}")
        if not force and s in man and all(_path(cfg, o).exists() for o in OUT[s]):
            print(f"[{s}] skipped (outputs exist, same config_hash {cfg['config_hash']})")
            continue
        print(f"[{s}] running ...", flush=True)
        t = time.time()
        info = importlib.import_module(f"logpulse.pipeline.{s}").run(cfg)
        man[s] = {"seconds": round(time.time() - t, 1), "outputs": OUT[s], "config_hash": cfg["config_hash"],
                  "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), "peak_rss_mb": _peak_rss_mb()}
        if isinstance(info, dict):
            man[s]["info"] = info
        mf.write_text(json.dumps(man, indent=1, default=str))
        print(f"[{s}] done in {man[s]['seconds']}s", flush=True)
    print(f"all steps finished in {time.time() - t_all:.1f}s; manifest: {mf}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main([a for a in args if a != "--force"], "--force" in args)
