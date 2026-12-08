"""Queryable CSV export (Day 1 slide step 2: "convert into a queryable structured format, e.g. CSV / Parquet").

Writes data/processed/csv/:
  bgl_structured_labeled.csv  every parsed line, with template id + template text, plus the label columns at the end
  templates.csv               the template table
The pipeline never reads these CSVs: Parquet stays the single source (SRS 2.1 rule 1). The label columns are in
this human-facing export only; feature and detector code reads bgl_structured.parquet, which has no labels.
"""
from __future__ import annotations

import polars as pl

from logpulse.config import proc


def run(cfg: dict) -> dict:
    out = proc(cfg)
    d = out / "csv"
    d.mkdir(exist_ok=True)
    t = pl.read_parquet(out / "templates.parquet")
    (pl.scan_parquet(out / "bgl_structured.parquet")
       .join(pl.scan_parquet(out / "templates.parquet").select("event_id", pl.col("template").alias("event_template")), on="event_id", how="left")
       .join(pl.scan_parquet(out / "bgl_labels.parquet"), on="line_id", how="left")
       .with_columns(pl.col("ts").dt.strftime("%Y-%m-%d %H:%M:%S"))
       .sort("seq")
       .sink_csv(d / "bgl_structured_labeled.csv"))
    t.with_columns(pl.col(pl.Datetime).dt.strftime("%Y-%m-%d %H:%M:%S")).write_csv(d / "templates.csv")
    # the template table also goes to the reports folder: small, readable, shareable
    info = {"csv_rows": pl.scan_csv(d / "bgl_structured_labeled.csv").select(pl.len()).collect().item(), "templates": t.height}
    print(info)
    return info
