"""Step 1: exploration pack and profile (FR-D1-03, 04, 31).

profile.json   time range, racks, nodes, components, levels, alert share, longest gaps, normal vs abnormal durations
explore/*.parquet  small pre-aggregated tables the Streamlit Explore page reads (fast page loads)
reports/figures/01..08 PNGs, the eight charts of SRS 12.3
Charts 6 and 7 read labels: allowed, they describe the ground truth for the audience; no feature or detector sees them.
"""
from __future__ import annotations

import datetime
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from logpulse.config import figures, proc  # noqa: E402

SPLIT_COLORS = {"train": "#e8eef7", "val": "#fdf1dc", "test": "#f8e1e1"}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _split_bands(ax, tl: pl.DataFrame):
    for s, c in SPLIT_COLORS.items():
        sub = tl.filter(pl.col("split") == s)
        if sub.height:
            ax.axvspan(sub["window_start"].min(), sub["window_start"].max(), color=c, alpha=0.6, lw=0, label=f"{s} split")


def aggregates(cfg: dict) -> dict[str, pl.DataFrame]:
    out = proc(cfg)
    st = pl.scan_parquet(out / "bgl_structured.parquet").select("line_id", "ts", "node", "rack", "component", "level")
    lab = pl.scan_parquet(out / "bgl_labels.parquet")
    tl = pl.read_parquet(out / "timeline_5m.parquet")
    on = pl.read_parquet(out / "onsets.parquet").filter(pl.col("scope") == "global")
    agg = {
        "lines_per_day": st.group_by(pl.col("ts").dt.date().alias("day")).len().sort("day").collect(),
        "levels": st.group_by("level").len().sort("len", descending=True).collect(),
        "components": st.group_by("component").len().sort("len", descending=True).collect(),
        "top_nodes": st.group_by("node").len().sort("len", descending=True).head(20).collect(),
        "top_racks": st.group_by("rack").len().sort("len", descending=True).head(20).collect(),
        "alert_categories": lab.filter(pl.col("is_alert")).group_by("label").len().sort("len", descending=True).collect(),
        "alerts_per_hour": (st.select("line_id", "ts").join(lab.filter(pl.col("is_alert")), on="line_id")
                              .group_by(pl.col("ts").dt.truncate("1h").alias("hour")).len().sort("hour").collect()),
        "level_by_component": st.group_by("component", "level").len().collect(),
    }
    runs = (tl.with_columns(pl.col("is_gap").rle_id().alias("run")).filter(pl.col("is_gap"))
              .group_by("run").agg(pl.col("window_start").min().alias("from"), pl.len().alias("windows"))
              .with_columns((pl.col("windows") * cfg["windows"]["primary_s"] / 60).alias("minutes")).sort("windows", descending=True))
    agg["gaps"] = runs.drop("run")
    agg["bursts"] = on.select("onset_id", "onset_ts", "duration_s", "n_alert_lines", "alert_categories", "split")
    agg["split_ranges"] = tl.filter(~pl.col("is_gap")).group_by("split").agg(pl.col("window_start").min().alias("start"),
                                                                           pl.col("window_start").max().alias("end"), pl.len().alias("windows"))
    return agg


def charts(cfg: dict, agg: dict[str, pl.DataFrame], tl: pl.DataFrame) -> list[str]:
    fig_dir, paths = figures(cfg), []

    def bar(df, x, title, fname, logy=False, color="#4c72b0", horiz=False):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        labels, vals = [str(v) for v in df[x].to_list()], df["len"].to_list()
        (ax.barh(labels[::-1], vals[::-1], color=color) if horiz else ax.bar(labels, vals, color=color))
        if logy:
            (ax.set_xscale if horiz else ax.set_yscale)("log")
        ax.set_title(title)
        (ax.set_xlabel if horiz else ax.set_ylabel)("lines" + (" (log scale)" if logy else ""))
        if not horiz:
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        p = fig_dir / fname
        _save(fig, p)
        paths.append(str(p))

    # 1 lines per day (log)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    _split_bands(ax, tl)
    d = agg["lines_per_day"]
    ax.bar(d["day"].to_list(), d["len"].to_list(), width=1.0, color="#4c72b0")
    ax.set_yscale("log")
    ax.set_title("1. Lines per day (log scale), with train/val/test split bands")
    ax.set_ylabel("lines per day")
    ax.legend(loc="upper right", fontsize=8)
    p = fig_dir / "01_lines_per_day.png"
    _save(fig, p)
    paths.append(str(p))
    bar(agg["levels"], "level", "2. Level distribution (log scale)", "02_levels.png", logy=True, color="#dd8452")
    bar(agg["components"], "component", "3. Lines per component (log scale): the 'service' role in BGL", "03_components.png", logy=True, color="#55a868")
    bar(agg["top_nodes"], "node", "4. Top 20 nodes (hardware locations) by volume", "04_top_nodes.png", horiz=True, color="#8172b3")
    bar(agg["top_racks"], "rack", "5. Top 20 racks by volume", "05_top_racks.png", color="#937860")
    bar(agg["alert_categories"].head(25), "label", "6. Alert category counts (ground-truth labels, log scale)", "06_alert_categories.png", logy=True, color="#c44e52")
    # 7 alert lines per hour, bursts shaded (FR-D1-31)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    _split_bands(ax, tl)
    a = agg["alerts_per_hour"]
    ax.plot(a["hour"].to_list(), a["len"].to_list(), lw=0.7, color="#c44e52", label="alert lines per hour")
    for r in agg["bursts"].iter_rows(named=True):   # min width 30 min so short bursts stay visible
        ax.axvspan(r["onset_ts"], r["onset_ts"] + datetime.timedelta(seconds=max(r["duration_s"], 1800)), color="#c44e52", alpha=0.12, lw=0)
    ax.set_yscale("symlog")
    ax.set_title("7. Alert lines per hour; shaded = alert bursts (abnormal periods), unshaded = normal operation")
    ax.legend(loc="upper right", fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    p = fig_dir / "07_alerts_per_hour.png"
    _save(fig, p)
    paths.append(str(p))
    # 8 time gaps
    fig, ax = plt.subplots(figsize=(12, 4))
    g = agg["gaps"].filter(pl.col("minutes") >= 30)
    ax.bar(g["from"].to_list(), g["minutes"].to_list(), width=1.0, color="#64b5cd")
    ax.set_yscale("log")
    ax.set_title(f"8. Collection gaps of 30 minutes or more ({g.height} gaps): outages, not quiet periods")
    ax.set_ylabel("gap length (minutes, log)")
    p = fig_dir / "08_time_gaps.png"
    _save(fig, p)
    paths.append(str(p))
    return paths


RAW_FIELDS = [  # SRS 4.1 / Appendix A: the raw BGL record
    ("label", "- or alert category", "ground truth; split off into bgl_labels.parquet (evaluation only)"),
    ("epoch", "Unix seconds", "master clock -> epoch, ts (UTC)"),
    ("date", "yyyy.mm.dd", "redundant with epoch, dropped"),
    ("node", "hardware location", "node; split into rack, midplane, nodecard (the 'resource' proxy)"),
    ("timestamp", "yyyy-mm-dd-hh.mm.ss.micro", "redundant with epoch, dropped"),
    ("node (repeat)", "same as node", "dropped"),
    ("type", "RAS or NULL", "type"),
    ("component", "KERNEL, APP, MMCS, ...", "component (the 'service' role)"),
    ("level", "INFO ... FATAL, FAILURE", "level, is_error"),
    ("content", "free text", "content; masked + Drain3 -> event_id (the 'error code' proxy)"),
]
TREND_COLS = ["n_lines", "n_error", "n_warning", "n_corrected", "n_retry_timeout", "n_restart", "n_new_templates"]


def schema(cfg: dict) -> dict:
    out = proc(cfg)
    st = pl.scan_parquet(out / "bgl_structured.parquet")
    ex = st.head(1).collect().row(0, named=True)
    sch = st.collect_schema()
    return {"raw_format": "plain text, one record per line, 10 space-separated fields (the 10th is free text)",
            "raw_fields": [{"position": i + 1, "field": f, "format": fmt, "becomes": to} for i, (f, fmt, to) in enumerate(RAW_FIELDS)],
            "structured_columns": [{"column": c, "dtype": str(t), "example": str(ex[c])[:60]} for c, t in sch.items()],
            "files": {"bgl_structured.parquet": "one row per line, no labels", "bgl_labels.parquet": "line_id, label, is_alert",
                      "csv/bgl_structured_labeled.csv": "queryable CSV export with template text and labels"}}


def noise_stats(cfg: dict) -> dict:
    out = proc(cfg)
    st = pl.scan_parquet(out / "bgl_structured.parquet")
    noise_ids = pl.read_parquet(out / "templates.parquet").filter(pl.col("is_noise"))["event_id"].implode()
    n = st.select(pl.len()).collect().item()
    empty = st.filter(pl.col("event_id").is_in(noise_ids)).select(pl.len()).collect().item()
    uniq = st.select("epoch", "node", "component", "level", "content").unique().select(pl.len()).collect().item()
    return {"empty_message_lines": empty, "exact_repeat_lines": n - uniq,
            "handling": "kept so row counts reconcile with the raw file; empty messages are flagged is_noise and excluded from key events, "
                        "precursor mining and first-rank evidence; same-second repeats are counted as volume (one fault can emit thousands)"}


def trends(cfg: dict, tl: pl.DataFrame) -> pl.DataFrame:
    f = pl.read_parquet(proc(cfg) / "window_features_5m.parquet").filter(pl.col("entity_type") == "global")
    d = (f.with_columns(pl.from_epoch(pl.col("window_id") * cfg["windows"]["primary_s"], time_unit="s").dt.date().alias("day"))
          .group_by("day").agg([pl.col(c).sum() for c in TREND_COLS]).sort("day")
          .with_columns((pl.col("n_error") / pl.col("n_lines")).alias("error_rate")))
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
    for ax, (col, lab) in zip(axes, [("error_rate", "error rate (error pressure)"), ("n_corrected", "corrected errors / day (PROXY: memory)"),
                                     ("n_retry_timeout", "timeouts+retries / day (PROXY: response time)"), ("n_restart", "restarts / day"),
                                     ("n_new_templates", "new templates / day (novelty)")]):
        _split_bands(ax, tl)
        ax.plot(d["day"].to_list(), d[col].to_list(), color="#4c72b0", lw=1)
        ax.set_ylabel(lab, fontsize=8)
        if col != "error_rate":
            ax.set_yscale("symlog")
    axes[0].set_title("11. Daily trends of the key metrics (global), with train / val / test bands")
    axes[0].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(figures(cfg) / "11_trends.png", dpi=120)
    plt.close(fig)
    return d


def run(cfg: dict) -> dict:
    out = proc(cfg)
    edir = out / "explore"
    edir.mkdir(exist_ok=True)
    tl = pl.read_parquet(out / "timeline_5m.parquet")
    agg = aggregates(cfg)
    for k, v in agg.items():
        v.write_parquet(edir / f"{k}.parquet")
    paths = charts(cfg, agg, tl)
    trends(cfg, tl).write_parquet(edir / "trends_daily.parquet")
    paths.append(str(figures(cfg) / "11_trends.png"))
    sch = schema(cfg)
    (out / "schema.json").write_text(json.dumps(sch, indent=1), encoding="utf-8")

    st = pl.scan_parquet(out / "bgl_structured.parquet")
    basic = st.select(pl.len().alias("n"), pl.col("ts").min().alias("t_min"), pl.col("ts").max().alias("t_max"),
                      pl.col("rack").n_unique().alias("racks"), pl.col("midplane").n_unique().alias("midplanes"),
                      pl.col("nodecard").n_unique().alias("nodecards"), pl.col("node").n_unique().alias("nodes"),
                      pl.col("event_id").n_unique().alias("templates")).collect().row(0, named=True)
    lab = pl.read_parquet(out / "bgl_labels.parquet")
    W = cfg["windows"]["primary_s"]
    span_h = (basic["t_max"] - basic["t_min"]).total_seconds() / 3600
    gap_h = tl["is_gap"].sum() * W / 3600
    b = agg["bursts"]
    burst_h = float(b["duration_s"].sum()) / 3600
    prof = {
        "n_lines": basic["n"], "t_min": str(basic["t_min"]), "t_max": str(basic["t_max"]), "days": round(span_h / 24, 2),
        "n_racks": basic["racks"], "n_midplanes": basic["midplanes"], "n_nodecards": basic["nodecards"], "n_nodes": basic["nodes"],
        "n_templates": basic["templates"],
        "components": agg["components"].rename({"len": "count"}).to_dicts(),
        "levels": agg["levels"].rename({"len": "count"}).to_dicts(),
        "alert_lines": int(lab["is_alert"].sum()), "alert_share": float(lab["is_alert"].mean()),
        "alert_categories": agg["alert_categories"].rename({"len": "count"}).to_dicts(),
        "longest_gaps": [{"from": str(r["from"]), "minutes": r["minutes"]} for r in agg["gaps"].head(10).to_dicts()],
        "operating_periods": {   # FR-D1-31
            "total_span_hours": round(span_h, 1), "collection_gap_hours": round(gap_h, 1),
            "alert_burst_hours": round(burst_h, 1), "n_alert_bursts": b.height,
            "alert_free_hours": round(span_h - gap_h - burst_h, 1),
            "definition": "burst = global alert lines with gaps below onset.gap_minutes; alert-free = covered time outside bursts and gaps"},
        "split_ranges": {r["split"]: {"start": str(r["start"]), "end": str(r["end"]), "windows": r["windows"]} for r in agg["split_ranges"].to_dicts()},
        "proxies": cfg["proxies"],
        "noise": noise_stats(cfg),
        "field_mapping_note": "BGL has no error code or resource field: the template id plays the error code, the node location is the resource.",
        "figures": paths,
    }
    (out / "profile.json").write_text(json.dumps(prof, indent=1, default=str), encoding="utf-8")
    info = {k: prof[k] for k in ("n_lines", "t_min", "t_max", "n_racks", "n_nodes", "alert_share")}
    info["operating_periods"] = prof["operating_periods"]
    print(info)
    return info
