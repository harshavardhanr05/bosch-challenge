"""Step 4: onsets and the density gate (FR-D1-14, DR-09). Ground truth for evaluation and Day 2 labels.

An onset is the first alert line after at least `gap_minutes` with no alert line in its scope (global, or per rack).
Reads labels: allowed, this is evaluation ground truth (SRS 2.1 rule 4).
"""
from __future__ import annotations

import polars as pl

from logpulse.config import proc, reports


def _onsets(alerts: pl.DataFrame, scope: str, gap_s: int) -> pl.DataFrame:
    over = ["rack"] if scope == "rack" else None
    srt = (["rack"] if over else []) + ["epoch", "line_id"]
    d = pl.col("epoch").diff()
    d = d.over(over) if over else d
    a = alerts.sort(srt).with_columns((d.is_null() | (d >= gap_s)).alias("is_onset"))
    b = pl.col("is_onset").cum_sum()
    a = a.with_columns((b.over(over) if over else b).alias("burst"))
    g = a.group_by((over or []) + ["burst"], maintain_order=True).agg(
        pl.col("epoch").min().alias("onset_epoch"), pl.col("line_id").first().alias("first_line_id"),
        pl.col("line_id").last().alias("last_line_id"), pl.len().cast(pl.Int64).alias("n_alert_lines"),
        pl.col("label").unique().sort().alias("alert_categories"), pl.col("rack").unique().sort().alias("racks"),
        (pl.col("epoch").max() - pl.col("epoch").min()).cast(pl.Float64).alias("duration_s"))
    ent = pl.lit("all") if scope == "global" else pl.col("rack")
    return g.with_columns(pl.lit(scope).alias("scope"), ent.alias("entity_id"))


def run(cfg: dict) -> dict:
    out, W, gap = proc(cfg), cfg["windows"]["primary_s"], cfg["onset"]["gap_minutes"] * 60
    st = pl.read_parquet(out / "bgl_structured.parquet", columns=["line_id", "epoch", "rack"])
    alerts = st.join(pl.read_parquet(out / "bgl_labels.parquet").filter(pl.col("is_alert")), on="line_id")
    tl = pl.read_parquet(out / "timeline_5m.parquet").select("window_id", "split")
    res = [_onsets(alerts, sc, gap).with_columns((pl.col("onset_epoch") // W).alias("window_id")).join(tl, on="window_id", how="left")
           for sc in ("global", "rack")]
    o = (pl.concat(res, how="diagonal").drop("burst", "window_id", "rack", strict=False)
         .with_columns(pl.from_epoch(pl.col("onset_epoch"), time_unit="s").cast(pl.Datetime("us", "UTC")).alias("onset_ts"))
         .sort("scope", "onset_epoch", "entity_id")
         .with_columns((pl.col("scope") + pl.lit("-") + pl.int_range(pl.len()).over("scope").cast(pl.String)).alias("onset_id")))
    o = o.select("onset_id", "scope", "entity_id", "onset_ts", "onset_epoch", "first_line_id", "last_line_id", "n_alert_lines",
                 "alert_categories", "racks", "duration_s", "split")
    o.write_parquet(out / "onsets.parquet")
    days = (st["epoch"].max() - st["epoch"].min()) / 86400
    per_split = o.group_by("scope", "split").len().sort("scope", "split")
    dens = {s: round(o.filter(pl.col("scope") == s).height / days, 2) for s in ("global", "rack")}
    gate_ok = dens["global"] <= cfg["onset"]["max_per_day"]
    # onsets per day (global) for the report
    per_day = (o.filter(pl.col("scope") == "global").group_by(pl.col("onset_ts").dt.date().alias("day")).len())
    lines = ["# Onset density gate (FR-D1-14)", "",
             f"Onset = first alert line after at least {cfg['onset']['gap_minutes']} minutes without an alert line in its scope.", "",
             f"- Days covered: {days:.1f}", f"- Global onsets: {o.filter(pl.col('scope') == 'global').height} ({dens['global']} per day)",
             f"- Rack onsets: {o.filter(pl.col('scope') == 'rack').height} ({dens['rack']} per day)",
             f"- Gate (global <= {cfg['onset']['max_per_day']} per day): **{'PASS, headline scope stays global' if gate_ok else 'FAIL, switch scope to rack or raise the gap'}**",
             f"- Configured headline scope: `{cfg['onset']['scope']}`",
             f"- Days with at least one global onset: {per_day.height}, max onsets in one day: {int(per_day['len'].max() or 0)}", "",
             "| scope | split | onsets |", "| --- | --- | --- |"]
    lines += [f"| {r['scope']} | {r['split']} | {r['len']} |" for r in per_split.iter_rows(named=True)]
    lines += ["", "Report the number of test onsets next to every percentage: with few onsets one hit moves recall a lot (SRS 9.5)."]
    (reports(cfg) / "onset_gate.md").write_text("\n".join(lines), encoding="utf-8")
    info = {"days": round(days, 1), "onsets_per_day": dens, "gate_pass": gate_ok,
            "per_split": {f"{r['scope']}/{r['split']}": r["len"] for r in per_split.iter_rows(named=True)}}
    print(info)
    return info
