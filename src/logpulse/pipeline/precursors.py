"""Step 3/4: precursor mining, leaky templates and slide event categories (FR-D1-13, 30; DR-10).

TRAIN split only. For each template: lift of "an onset starts within H minutes after the window ends" given the template
appears in the window, with minimum support, a one-sided Fisher p-value and a Benjamini-Hochberg q-value.
leaky_templates.json: templates whose train alert rate >= 0.8, or that are mostly at fatal levels. Day 2 excludes them.
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl
from scipy.stats import fisher_exact

from logpulse.config import proc

CATEGORIES = [  # FR-D1-30: the slide's "important events", mapped to BGL
    ("errors", "n_error", "lines at ERROR, SEVERE, FATAL or FAILURE level"),
    ("warnings", "n_warning", "lines at WARNING level"),
    ("restarts", "n_restart", "restart / shutdown / start-up messages (keyword rule)"),
    ("timeouts and retries", "n_retry_timeout", "proxy for response time: timeout and retry messages"),
    ("corrected errors", "n_corrected", "proxy for memory/cache pressure: corrected ECC/parity errors"),
    ("slow requests", None, "not present in BGL (no request latency field)"),
]


def window_labels(cfg: dict, split: str = "train") -> pl.DataFrame:
    """(window_id, y) for non-gap windows of a split that do not overlap an alert burst. y = onset within H after window end."""
    out, W, H = proc(cfg), cfg["windows"]["primary_s"], cfg["predict"]["horizon_minutes"] * 60
    tl = pl.read_parquet(out / "timeline_5m.parquet").filter((pl.col("split") == split) & ~pl.col("is_gap"))
    on = pl.read_parquet(out / "onsets.parquet").filter(pl.col("scope") == "global").sort("onset_epoch")
    oe = on["onset_epoch"].to_numpy()
    be = oe + on["duration_s"].to_numpy().astype(np.int64)
    w0 = tl["window_id"].to_numpy() * W
    # drop windows overlapping a burst: burst [s, e] overlaps window [w0, w0+W) when s < w0+W and e >= w0
    k = np.searchsorted(oe, w0 + W, side="left") - 1          # last burst starting before the window ends
    in_burst = (k >= 0) & (np.where(k >= 0, be[np.maximum(k, 0)], -1) >= w0)
    pos = np.searchsorted(oe, w0 + W, side="left")
    y = (pos < len(oe)) & (oe[np.minimum(pos, len(oe) - 1)] < w0 + W + H)
    return pl.DataFrame({"window_id": tl["window_id"].to_numpy()[~in_burst], "y": y[~in_burst]})


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    if n == 0:
        return p
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    r = np.empty(n)
    r[o] = np.minimum(q, 1)
    return r


def run(cfg: dict) -> dict:
    out, W = proc(cfg), cfg["windows"]["primary_s"]
    base = window_labels(cfg, "train")
    p0, N, Y = float(base["y"].mean()), base.height, int(base["y"].sum())
    # presence of every template per window from the full structured table (not only the top-K)
    st = pl.scan_parquet(out / "bgl_structured.parquet").select((pl.col("epoch") // W).alias("window_id"), "event_id")
    noise = pl.read_parquet(out / "templates.parquet").filter(pl.col("is_noise"))["event_id"].implode()
    pres = st.unique().collect().join(base, on="window_id").filter(~pl.col("event_id").is_in(noise))
    rows = []
    for (ev,), g in pres.group_by("event_id"):
        present = g.height
        a = int(g["y"].sum())
        b, c = present - a, Y - a
        d = (N - present) - c
        if present < 20 or p0 == 0:
            continue                                                    # minimum support
        _, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append({"event_id": int(ev), "lift_30m": (a / present) / p0, "support": present, "hits": a, "p_value": float(p)})
    pre = pl.DataFrame(rows, schema={"event_id": pl.Int32, "lift_30m": pl.Float64, "support": pl.Int64, "hits": pl.Int64, "p_value": pl.Float64})
    pre = pre.with_columns(pl.Series("q_value", bh(pre["p_value"].to_numpy()))).sort("lift_30m", descending=True)
    pre.write_parquet(out / "precursors.parquet")

    # leaky templates: train lines only
    tl = pl.read_parquet(out / "timeline_5m.parquet").filter(pl.col("split") == "train")
    t_end = (int(tl["window_id"].max()) + 1) * W
    s = (pl.scan_parquet(out / "bgl_structured.parquet").select("line_id", "epoch", "event_id", "level").filter(pl.col("epoch") < t_end)
           .join(pl.scan_parquet(out / "bgl_labels.parquet"), on="line_id").group_by("event_id")
           .agg(pl.col("is_alert").mean().alias("alert_rate"), pl.col("level").is_in(cfg["parse"]["fatal_levels"]).mean().alias("fatal_share"),
                pl.len().alias("n")).collect())
    leaky = s.filter((pl.col("alert_rate") >= 0.8) | (pl.col("fatal_share") >= 0.5))["event_id"].to_list()
    (out / "leaky_templates.json").write_text(json.dumps(sorted(int(x) for x in leaky)))

    # FR-D1-30 event categories: count, share and lift on train windows
    f = pl.read_parquet(out / "window_features_5m.parquet").filter(pl.col("entity_type") == "global")
    tot = f.select([pl.col(c).sum() for _, c, _ in CATEGORIES if c] + [pl.col("n_lines").sum()]).row(0, named=True)
    fb = f.join(base, on="window_id")
    cats = []
    for name, col, desc in CATEGORIES:
        if col is None:
            cats.append({"category": name, "metric": None, "count": None, "share": None, "windows_present_train": None,
                         "lift_30m": None, "description": desc, "present_in_bgl": False})
            continue
        m = fb.filter(pl.col(col) > 0)
        lift = float(m["y"].mean() / p0) if m.height and p0 else None
        cats.append({"category": name, "metric": col, "count": int(tot[col]), "share": tot[col] / tot["n_lines"],
                     "windows_present_train": m.height, "lift_30m": lift, "description": desc, "present_in_bgl": True})
    pl.DataFrame(cats).write_parquet(out / "event_categories.parquet")

    info = {"train_windows": N, "positive_rate": p0, "templates_tested": pre.height,
            "significant_q05": int((pre["q_value"] < 0.05).sum()), "leaky": len(leaky)}
    print(info)
    with pl.Config(tbl_rows=12):
        print(pre.head(12))
    return info
