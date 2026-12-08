"""Step 2: 5-minute timeline and the fixed split (FR-D1-08, DR-04).

One row for every 5-minute step, so gaps are explicit. The split is made over NON-GAP windows in time order:
first 60% train, next 15% val, last 25% test, with 60 minutes of purge after each boundary.
"""
from __future__ import annotations

import polars as pl

from logpulse.config import proc


def run(cfg: dict) -> dict:
    out, W = proc(cfg), cfg["windows"]["primary_s"]
    present = (pl.read_parquet(out / "bgl_structured.parquet", columns=["epoch"])
               .select((pl.col("epoch") // W).alias("window_id")).unique().sort("window_id"))
    ids = present["window_id"]
    tl = (pl.DataFrame({"window_id": pl.int_range(ids.min(), ids.max() + 1, eager=True, dtype=pl.Int64)})
          .join(present.with_columns(pl.lit(False).alias("is_gap")), on="window_id", how="left")
          .with_columns(pl.col("is_gap").fill_null(True)))
    ng = tl.filter(~pl.col("is_gap"))["window_id"]
    n, s = len(ng), cfg["split"]
    b1, b2 = ng[int(n * s["train"])], ng[int(n * (s["train"] + s["val"]))]
    pw = s["purge_minutes"] * 60 // W
    split = (pl.when(pl.col("window_id") < b1).then(pl.lit("train"))
               .when(pl.col("window_id") < b1 + pw).then(pl.lit("purge"))
               .when(pl.col("window_id") < b2).then(pl.lit("val"))
               .when(pl.col("window_id") < b2 + pw).then(pl.lit("purge"))
               .otherwise(pl.lit("test")))
    tl = tl.with_columns(pl.from_epoch(pl.col("window_id") * W, time_unit="s").cast(pl.Datetime("us", "UTC")).alias("window_start"),
                         split.alias("split")).select("window_id", "window_start", "is_gap", "split").sort("window_id")
    assert tl["window_id"].diff().drop_nulls().eq(1).all(), "timeline has holes"
    tl.write_parquet(out / "timeline_5m.parquet")
    sizes = tl.filter(~pl.col("is_gap")).group_by("split").len().sort("split")
    info = {"windows": tl.height, "non_gap": n, "gap": tl.height - n,
            "split_non_gap": dict(zip(sizes["split"].to_list(), sizes["len"].to_list())),
            "boundaries": {"val_start": str(tl.filter(pl.col("window_id") == b1)["window_start"][0]),
                           "test_start": str(tl.filter(pl.col("window_id") == b2)["window_start"][0])}}
    print(info)
    return info
