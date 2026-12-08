"""Step 3: window features and template counts (FR-D1-09, 10, 28; DR-05, DR-06).

Entities: global, component, rack, midplane. Only windows with at least one line are stored.
n_new_templates counts templates whose first occurrence in the whole log falls in the window (causal).
"""
from __future__ import annotations

import polars as pl

from logpulse.config import proc

ENTITIES = {"global": pl.lit("all"), "component": pl.col("component"), "rack": pl.col("rack"), "midplane": pl.col("midplane")}
FEATURES = ["n_lines", "n_error", "error_rate", "n_warning", "n_distinct_nodes", "n_distinct_templates", "n_new_templates",
            "template_entropy", "top_template_share", "n_corrected", "n_retry_timeout", "n_restart"]


def _lines(cfg: dict, W: int) -> pl.LazyFrame:
    out = proc(cfg)
    st = pl.scan_parquet(out / "bgl_structured.parquet").select("seq", "epoch", "node", "rack", "midplane", "component", "level", "is_error", "event_id")
    flags = pl.scan_parquet(out / "templates.parquet").select("event_id", "is_corrected_err", "is_retry_timeout", "is_restart")
    first = st.group_by("event_id").agg(pl.col("seq").min().alias("first_seq"))
    return (st.join(flags, on="event_id").join(first, on="event_id")
              .with_columns((pl.col("epoch") // W).alias("window_id"), (pl.col("seq") == pl.col("first_seq")).alias("is_first")))


def window_features(cfg: dict, W: int):
    lf, warn = _lines(cfg, W), cfg["parse"]["warning_levels"]
    feats, per_events = [], {}
    for etype, expr in ENTITIES.items():
        base = lf.with_columns(expr.alias("entity_id"))
        pe = base.group_by("window_id", "entity_id", "event_id").agg(pl.len().alias("n"))
        per_events[etype] = pe
        ev = (pe.with_columns((pl.col("n") / pl.col("n").sum().over("window_id", "entity_id")).alias("p"))
                .group_by("window_id", "entity_id")
                .agg((-(pl.col("p") * pl.col("p").log()).sum()).alias("template_entropy"), pl.col("p").max().alias("top_template_share"),
                     pl.len().cast(pl.Int32).alias("n_distinct_templates")))
        main = base.group_by("window_id", "entity_id").agg(
            pl.len().cast(pl.Int64).alias("n_lines"), pl.col("is_error").sum().cast(pl.Int64).alias("n_error"),
            pl.col("level").is_in(warn).sum().cast(pl.Int64).alias("n_warning"),
            pl.col("node").n_unique().cast(pl.Int32).alias("n_distinct_nodes"),
            pl.col("is_corrected_err").sum().cast(pl.Int64).alias("n_corrected"),
            pl.col("is_retry_timeout").sum().cast(pl.Int64).alias("n_retry_timeout"),
            pl.col("is_restart").sum().cast(pl.Int64).alias("n_restart"),
            pl.col("is_first").sum().cast(pl.Int64).alias("n_new_templates"))
        feats.append(main.join(ev, on=["window_id", "entity_id"])
                         .with_columns(pl.lit(etype).alias("entity_type"), (pl.col("n_error") / pl.col("n_lines")).alias("error_rate"))
                         .select("window_id", "entity_type", "entity_id", *FEATURES))
    return pl.concat(feats), per_events


def run(cfg: dict) -> dict:
    out = proc(cfg)
    W5, W1 = cfg["windows"]["primary_s"], cfg["windows"]["zoom_s"]
    f5, pe = window_features(cfg, W5)
    f5 = f5.sort("entity_type", "entity_id", "window_id").collect()
    f5.write_parquet(out / "window_features_5m.parquet")
    tl = pl.scan_parquet(out / "timeline_5m.parquet").filter(pl.col("split") == "train").select("window_id")
    topk = (pe["global"].join(tl, on="window_id").group_by("event_id").agg(pl.col("n").sum()).sort(["n", "event_id"], descending=[True, False])
            .head(cfg["windows"]["top_k_templates"]).collect()["event_id"].to_list())          # top-K by TRAIN frequency
    cnt = [pe[e].with_columns(pl.when(pl.col("event_id").is_in(topk)).then(pl.col("event_id")).otherwise(-1).cast(pl.Int32).alias("event_id"))
             .group_by("window_id", "entity_id", "event_id").agg(pl.col("n").sum().cast(pl.Int32).alias("count"))
             .with_columns(pl.lit(e).alias("entity_type")).select("window_id", "entity_type", "entity_id", "event_id", "count")
           for e in ("global", "component")]
    cnt = pl.concat(cnt).collect().sort("entity_type", "entity_id", "window_id", "event_id")
    cnt.write_parquet(out / "template_counts_5m.parquet")
    f1, _ = window_features(cfg, W1)
    f1 = f1.sort("entity_type", "entity_id", "window_id").collect()
    f1.write_parquet(out / "window_features_1m.parquet")

    # acceptance checks (FR-D1-09, 10, 28)
    n_total = pl.scan_parquet(out / "bgl_structured.parquet").select(pl.len()).collect().item()
    g5 = f5.filter(pl.col("entity_type") == "global")
    flagged_lines = (pl.scan_parquet(out / "bgl_structured.parquet").join(pl.scan_parquet(out / "templates.parquet").select("event_id", "is_restart"), on="event_id")
                     .select(pl.col("is_restart").sum()).collect().item())
    tot = cnt.filter(pl.col("entity_type") == "global").group_by("window_id").agg(pl.col("count").sum()).join(g5.select("window_id", "n_lines"), on="window_id")
    info = {"rows_5m": f5.height, "rows_1m": f1.height, "template_count_rows": cnt.height,
            "global_n_lines_sum_ok": int(g5["n_lines"].sum()) == n_total,
            "global_1m_sum_ok": int(f1.filter(pl.col("entity_type") == "global")["n_lines"].sum()) == n_total,
            "template_counts_sum_ok": bool((tot["count"] == tot["n_lines"]).all()),
            "n_restart_sum_ok": int(g5["n_restart"].sum()) == int(flagged_lines)}
    print(info)
    assert all(v for k, v in info.items() if k.endswith("_ok")), info
    return info
