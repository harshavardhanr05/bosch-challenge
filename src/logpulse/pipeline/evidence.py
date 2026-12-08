"""Evidence for every anomaly (FR-D1-20): top 5 templates by count x log((count+1)/(baseline+1)) and up to 5 line ids
(the FIRST line of each top template in that window and entity, so a viewer opens the very first symptom)."""
from __future__ import annotations

import json

import pandas as pd
import polars as pl

from logpulse.config import proc

EXPR = {"global": pl.lit("all"), "component": pl.col("component"), "rack": pl.col("rack")}


def attach(cfg: dict, d: pd.DataFrame) -> pd.DataFrame:
    out, W = proc(cfg), cfg["windows"]["primary_s"]
    st = (pl.read_parquet(out / "bgl_structured.parquet", columns=["line_id", "seq", "epoch", "event_id", "component", "rack"])
            .with_columns((pl.col("epoch") // W).alias("window_id")))
    noise = pl.read_parquet(out / "templates.parquet", columns=["event_id", "is_noise"])
    st = st.join(noise, on="event_id", how="left").with_columns(pl.col("is_noise").fill_null(False))
    tl = pl.read_parquet(out / "timeline_5m.parquet").filter((pl.col("split") == "train") & ~pl.col("is_gap"))
    n_train = tl.height
    res = []
    for et, expr in EXPR.items():
        a = pl.from_pandas(d.loc[d.entity_type == et, ["anomaly_id", "window_id", "entity_id"]]).with_columns(pl.col("window_id").cast(pl.Int64))
        if a.height == 0:
            continue
        lines = st.with_columns(expr.alias("entity_id"))
        base = (lines.join(tl.select("window_id"), on="window_id").group_by("entity_id", "event_id").len()
                .with_columns((pl.col("len") / n_train).alias("baseline")).drop("len"))       # mean count per train window
        cur = (lines.join(a, on=["window_id", "entity_id"]).sort("seq").group_by("anomaly_id", "event_id", maintain_order=True)
               .agg(pl.len().alias("count"), pl.col("line_id").first().alias("line_id"), pl.col("entity_id").first(), pl.col("is_noise").first()))
        cur = (cur.join(base, on=["entity_id", "event_id"], how="left").with_columns(pl.col("baseline").fill_null(0.0))
               .with_columns((pl.col("count") / (pl.col("baseline") + 0.5)).alias("lift"),
                             (pl.col("count") * ((pl.col("count") + 1) / (pl.col("baseline") + 1)).log()).alias("contrib"))
               .sort(["anomaly_id", "is_noise", "contrib", "event_id"], descending=[False, False, True, False])   # empty-message noise ranks last
               .group_by("anomaly_id", maintain_order=True).head(5))
        res.append(cur.group_by("anomaly_id", maintain_order=True)
                      .agg(pl.struct("event_id", "count", "baseline", "lift").alias("tt"), pl.col("line_id").alias("evidence_line_ids")))
    ev = pl.concat(res).to_pandas()
    ev["top_templates"] = ev["tt"].map(lambda L: json.dumps([{"event_id": int(x["event_id"]), "count": int(x["count"]),
                                                               "baseline": round(float(x["baseline"]), 4), "lift": round(float(x["lift"]), 3)} for x in L]))
    ev["evidence_line_ids"] = ev["evidence_line_ids"].map(lambda x: [int(i) for i in x])
    return d.merge(ev.drop(columns="tt"), on="anomaly_id", how="left")
