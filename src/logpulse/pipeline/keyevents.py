"""Step 3: rank key events (FR-D1-12).

Templates ranked on three label-free-or-train-only views: error-level share, frequency spike against the train
baseline (peak window count / mean train-window count), and precursor lift (train only). Top 30 kept.
"""
from __future__ import annotations

import polars as pl

from logpulse.config import proc


def run(cfg: dict) -> dict:
    out, W = proc(cfg), cfg["windows"]["primary_s"]
    t = pl.read_parquet(out / "templates.parquet").filter(~pl.col("is_noise"))
    tl = pl.read_parquet(out / "timeline_5m.parquet")
    train_w = tl.filter((pl.col("split") == "train") & ~pl.col("is_gap")).select("window_id")
    per_w = (pl.scan_parquet(out / "bgl_structured.parquet").select((pl.col("epoch") // W).alias("window_id"), "event_id")
               .group_by("window_id", "event_id").len().collect())
    base = per_w.join(train_w, on="window_id").group_by("event_id").agg((pl.col("len").sum() / train_w.height).alias("train_mean_per_window"))
    peak = per_w.sort("len", descending=True).group_by("event_id", maintain_order=True).first().rename({"len": "peak_count", "window_id": "peak_window_id"})
    pre = pl.read_parquet(out / "precursors.parquet").select("event_id", "lift_30m", "q_value", "support")
    n_total = int(t["n_lines"].sum())
    k = (t.join(base, on="event_id", how="left").join(peak, on="event_id", how="left").join(pre, on="event_id", how="left")
          .with_columns(pl.col("train_mean_per_window").fill_null(0.0))
          .with_columns((pl.col("peak_count") / (pl.col("train_mean_per_window") + 0.5)).alias("spike_ratio"),
                        (pl.col("n_lines") / n_total).alias("share"),
                        pl.when(pl.col("is_restart")).then(pl.lit("restart"))
                          .when(pl.col("is_retry_timeout")).then(pl.lit("timeout/retry"))
                          .when(pl.col("is_corrected_err")).then(pl.lit("corrected error"))
                          .when(pl.col("top_level").is_in(cfg["parse"]["error_levels"])).then(pl.lit("error"))
                          .when(pl.col("top_level").is_in(cfg["parse"]["warning_levels"])).then(pl.lit("warning"))
                          .otherwise(pl.lit("info")).alias("category"))
          .with_columns(((pl.col("error_share").rank() + pl.col("spike_ratio").rank() + pl.col("lift_30m").fill_null(0).rank())
                         / (3 * pl.len())).alias("key_score"))
          .sort("key_score", descending=True))
    # FR-D1-28/30: every flagged slide category appears in the table even if it ranks below the top 30
    top = k.head(30)
    extra = k.filter(pl.col("category").is_in(["restart", "timeout/retry", "corrected error", "warning"]) & ~pl.col("event_id").is_in(top["event_id"].implode()))
    extra = extra.group_by("category", maintain_order=True).head(2).select(k.columns)
    key = pl.concat([top.with_columns(pl.lit(True).alias("in_top30")), extra.with_columns(pl.lit(False).alias("in_top30"))])
    cols = ["event_id", "name", "template", "category", "top_component", "top_level", "n_lines", "share", "error_share",
            "train_mean_per_window", "peak_count", "spike_ratio", "lift_30m", "q_value", "key_score", "in_top30",
            "is_corrected_err", "is_retry_timeout", "is_restart"]
    key.select(cols).write_parquet(out / "key_events.parquet")
    info = {"rows": key.height, "categories": key["category"].value_counts().to_dicts()}
    print(info)
    return info
