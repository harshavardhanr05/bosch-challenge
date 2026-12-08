"""Step 3: baselines (FR-D1-11, DR-07).

For each entity and metric: trailing 24-hour rolling median and MAD SHIFTED BY ONE WINDOW (no look-ahead), plus an
hour-of-day profile fitted on TRAIN windows only. z_robust is measured against max(median, hod_median), so a usual
daily peak is not a spike.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from logpulse.config import proc

METRICS = ["n_lines", "error_rate", "n_new_templates", "n_corrected", "n_retry_timeout"]   # n_retry_timeout = response-time proxy (slide step 4)
ENTITY_TYPES = ("global", "component", "rack")


def rolling_baseline(wide: pd.DataFrame, n: int, mp: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trailing median and MAD, shifted by one window so window t uses only windows < t."""
    med = wide.rolling(n, min_periods=mp).median().shift(1)
    mad = (wide - med).abs().rolling(n, min_periods=mp).median().shift(1)
    return med, mad


def run(cfg: dict) -> dict:
    out, W = proc(cfg), cfg["windows"]["primary_s"]
    n, mp, zt = cfg["windows"]["baseline_windows"], cfg["windows"]["baseline_min_periods"], cfg["detect"]["z_threshold"]
    f = pd.read_parquet(out / "window_features_5m.parquet", columns=["window_id", "entity_type", "entity_id"] + METRICS)
    tl = pd.read_parquet(out / "timeline_5m.parquet")
    # Real-data fix: 77% of BGL's 5-minute steps are collection gaps (no line anywhere). Gaps are outages, not quiet
    # periods (SRS 12.3, chart 8), so the rolling window runs over NON-GAP windows only: "the last 288 active windows".
    # Inside a non-gap window, an entity with no lines is a true zero.
    idx = pd.Index(tl.loc[~tl.is_gap, "window_id"].to_numpy(), name="window_id")
    hour = ((idx.to_numpy() * W) // 3600) % 24
    is_train = np.isin(idx.to_numpy(), tl.loc[(tl.split == "train") & ~tl.is_gap, "window_id"].to_numpy())
    res = []
    for et in ENTITY_TYPES:
        g = f[f.entity_type == et]
        keys = g[["window_id", "entity_id"]]
        for m in METRICS:
            wide = g.pivot(index="window_id", columns="entity_id", values=m).reindex(idx)
            if m != "error_rate":
                wide = wide.fillna(0.0)                                # no lines = zero count; error_rate stays undefined
            med, mad = rolling_baseline(wide, n, mp)
            hod = wide.loc[is_train].groupby(hour[is_train]).median().reindex(hour).set_axis(idx)   # TRAIN windows only
            ref = np.fmax(med, hod)                                     # seasonality guard
            floor = cfg["detect"]["min_scale"][m]
            scale = np.fmax(np.fmax(1.4826 * mad, 0.1 * med.abs()), floor)
            scale = scale.where(med.notna())
            parts = {"value": wide, "median": med, "mad": mad, "hod_median": hod, "z_robust": (wide - ref) / scale,
                     "upper_band": ref + zt * scale, "lower_band": (med - zt * scale).clip(lower=0.0)}
            long = pd.concat({k: v.stack(future_stack=True) for k, v in parts.items()}, axis=1).reset_index()
            long = long.merge(keys, on=["window_id", "entity_id"])       # keep only windows that had lines
            long["entity_type"], long["metric"] = et, m
            res.append(long)
    b = pd.concat(res, ignore_index=True)[["window_id", "entity_type", "entity_id", "metric", "value", "median", "mad", "hod_median",
                                          "z_robust", "upper_band", "lower_band"]]
    b = b.sort_values(["entity_type", "entity_id", "metric", "window_id"]).reset_index(drop=True)
    b.to_parquet(out / "baselines_5m.parquet", index=False)
    info = {"rows": len(b), "z_over_threshold_share": float((b.z_robust > zt).mean())}
    print(info)
    return info
