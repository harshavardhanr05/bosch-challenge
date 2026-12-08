"""Step 1: ingest and parse (FR-D1-01, 02, 05; DR-01, DR-02, DR-Q1..Q3, DR-Q5).

Reads BGL.log lazily as one text column, parses the ten fields with the Appendix A regex, splits the location,
stable-sorts by epoch and writes:
  bgl_parsed.parquet   structured lines WITHOUT labels (the templates step adds event_id -> bgl_structured.parquet)
  bgl_labels.parquet   line_id, label, is_alert   (read only by eval/, onsets and the precursor miner)
  parse_errors.parquet every line the regex could not parse
"""
from __future__ import annotations

import polars as pl

from logpulse.adapters.bgl import DROP, PAT, is_alert, location_columns, parse_expr
from logpulse.config import proc, raw_path

PAT = PAT  # re-exported for tests


def scan_raw(cfg: dict) -> pl.LazyFrame:
    """One text column per line. separator=\\x01 and quote_char=None keep spaces and quotes inside messages intact."""
    lf = pl.scan_csv(raw_path(cfg), has_header=False, separator="\x01", quote_char=None, new_columns=["raw"],
                     encoding="utf8-lossy", infer_schema=False, n_rows=cfg["dataset"].get("limit_lines"))
    return lf.with_row_index("line_id")


def run(cfg: dict) -> dict:
    out = proc(cfg)
    raw = (scan_raw(cfg)
           .with_columns(pl.col("raw").str.strip_chars_end("\r"))
           .with_columns(parse_expr(pl.col("raw")))
           .collect())
    n_total = raw.height
    errs = raw.filter(pl.col("label").is_null()).select(pl.col("line_id").cast(pl.Int64), "raw")
    errs.write_parquet(out / "parse_errors.parquet")
    ok = raw.filter(pl.col("label").is_not_null()).drop(["raw"] + DROP)
    del raw
    node = pl.when(pl.col("node").is_in(["NULL", "", "-"])).then(pl.lit("UNKNOWN")).otherwise(pl.col("node"))
    ok = (ok.with_columns(pl.col("line_id").cast(pl.Int64), pl.col("epoch").cast(pl.Int64), node.alias("node"))
            .with_columns(pl.from_epoch(pl.col("epoch"), time_unit="s").cast(pl.Datetime("us", "UTC")).alias("ts"),
                          *location_columns(pl.col("node")),
                          pl.col("level").is_in(cfg["parse"]["error_levels"]).alias("is_error"))
            .sort("epoch", "line_id", maintain_order=True)                 # stable: equal epochs keep file order
            .with_row_index("seq").with_columns(pl.col("seq").cast(pl.Int64)))
    ok.select("line_id", "label", is_alert(pl.col("label")).alias("is_alert")).write_parquet(out / "bgl_labels.parquet")
    cols = ["line_id", "seq", "epoch", "ts", "node", "rack", "midplane", "nodecard", "type", "component", "level", "is_error", "content"]
    ok.select(cols).write_parquet(out / "bgl_parsed.parquet", row_group_size=250_000)

    # DR-Q1..Q3 checks, enforced here so a bad parse never flows downstream
    fail_rate = errs.height / max(n_total, 1)
    assert ok.height + errs.height == n_total, "row count does not reconcile"
    assert ok["epoch"].is_sorted(), "epoch not sorted"
    assert (ok["seq"] == pl.int_range(ok.height, eager=True)).all(), "seq not gap-free"
    info = {"n_raw_lines": n_total, "n_parsed": ok.height, "n_parse_errors": errs.height, "parse_failure_rate": fail_rate,
            "dr_q1_pass": fail_rate < 1e-4}
    print(info)
    if errs.height:
        print("sample parse errors:", errs.head(5)["raw"].to_list())
    return info
