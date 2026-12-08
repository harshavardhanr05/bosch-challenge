"""Step 5: validation-only threshold tuning (SRS 12.11).

Sweeps the medium cut on VALIDATION only, picks the lowest cut inside the false-alarm budget, freezes it and runs the
test split exactly once. Never hand-tune on test. The frozen cut is recorded in eval_day1_tuned.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from logpulse.config import figures, proc
from logpulse.pipeline.evaluate import ablation, chart, early_warning, qualifying


def reseverity(an: pd.DataFrame, cut_med: float, cut_high: float) -> pd.DataFrame:
    """Re-derive severity from stored scores with the same caps as detect.py."""
    a = an.copy()
    ok = a.cap_reason == "passed"
    a["severity"] = np.where(ok & (a.score_fused >= cut_high), "high", np.where(ok & (a.score_fused >= cut_med), "medium", "low"))
    return a


def run(cfg: dict) -> dict:
    out, W, lb = proc(cfg), cfg["windows"]["primary_s"], cfg["eval"]["lookback_minutes"]
    budget = cfg["eval"]["max_fa_per_day"]
    an = pd.read_parquet(out / "anomalies.parquet")
    on = pd.read_parquet(out / "onsets.parquet")
    tl = pd.read_parquet(out / "timeline_5m.parquet")
    grid = []
    for cut in np.round(np.arange(0.10, 0.81, 0.05), 2):                     # sweep on VALIDATION only
        r = early_warning(qualifying(reseverity(an, cut, max(cut + 0.2, 0.8))), on, tl, "val", W, lb)
        grid.append({"cut": float(cut), **{k: r[k] for k in ("hits", "recall", "lead_median_min", "false_alarms_per_day", "episode_precision", "episodes")}})
    ok = [g for g in grid if g["false_alarms_per_day"] <= budget]
    best = min(ok, key=lambda g: g["cut"]) if ok else max(grid, key=lambda g: g["cut"])
    frozen = {"medium_cut": best["cut"], "high_cut": max(best["cut"] + 0.2, 0.8), "chosen_on": "val", "max_fa_per_day": budget,
              "rule": "lowest medium cut whose validation false alarms per day stay within the budget"}
    base = an.assign(severity=an["severity_default"]) if "severity_default" in an else an
    an = base
    tuned = reseverity(an, frozen["medium_cut"], frozen["high_cut"])
    val = early_warning(qualifying(tuned), on, tl, "val", W, lb)
    test = early_warning(qualifying(tuned), on, tl, "test", W, lb)            # ONE test run, thresholds frozen
    strip = lambda r: {k: v for k, v in r.items() if k != "per_onset_hit"}  # noqa: E731
    res = {"grid_val": grid, "frozen": frozen, "val": strip(val), "test": strip(test),
           "ablation": ablation(cfg, an, on, tl, W, lb, frozen["medium_cut"]),
           "honesty": {"test_onsets": test["n_onsets"], "test_evaluations": 2,
                        "note": "cut chosen on validation only; the detector was changed once after the first test evaluation "
                                "(timeout/retry proxy added), so the test split has been used twice; counts reported next to every rate"}}
    # the frozen validation cut becomes the operating severity used by services, UI and findings;
    # the default-cut severity is kept in severity_default so evaluate.py stays reproducible
    tuned["severity_default"] = an["severity"]
    tuned.to_parquet(out / "anomalies.parquet", index=False)
    (out / "eval_day1_tuned.json").write_text(json.dumps(res, indent=1, default=float))
    chart({"val": val, "test": test}, figures(cfg) / "10_early_warning_tuned.png")
    info = {"frozen": frozen, "val": {k: val[k] for k in ("n_onsets", "hits", "recall", "lead_median_min", "false_alarms_per_day", "episode_precision")},
            "test": {k: test[k] for k in ("n_onsets", "hits", "recall", "lead_median_min", "false_alarms_per_day", "episode_precision")}}
    print(json.dumps(info, indent=1, default=float))
    print(pd.DataFrame(res["ablation"]).to_string())
    return info
