"""Step 2: masking, Drain3 and the template table (FR-D1-06, 07, 28; DR-01, DR-03, DR-Q4).

Masks variable tokens in Python (lookarounds), mines templates with Drain3 on the UNIQUE masked contents only,
reads the final templates after the pass, maps event_id back to every line and writes bgl_structured.parquet.
"""
from __future__ import annotations

import re

import polars as pl
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig

from logpulse import llm
from logpulse.config import proc, reports

FLAG_RULES = {"is_corrected_err": "corrected_err", "is_retry_timeout": "retry_timeout", "is_restart": "restart"}
_STOP = {"<NUM>", "<HEX>", "<IP>", "<NODE>", "<*>"}


def masker(cfg: dict):
    rules = [(re.compile(r["pattern"]), r["repl"]) for r in cfg["masking"]["rules"]]

    def mask(s: str) -> str:
        for rx, repl in rules:
            s = rx.sub(repl, s)
        return re.sub(r"\s+", " ", s).strip()
    return mask


def rule_name(template: str) -> str:
    """Readable fallback name when no LLM is used: the first meaningful words of the template."""
    words = [w.strip(".,:;") for w in template.split() if w not in _STOP and not w.startswith("<")]
    words = [w for w in words if w and not re.fullmatch(r"[\W\d_]+", w)]
    return " ".join(words[:7])[:70] or template[:70]


def rule_severity(error_share: float, fatal_share: float, corrected: bool, retry: bool, warn_share: float) -> str:
    if fatal_share >= 0.5 or error_share >= 0.5:
        return "failure"
    if corrected or retry or warn_share >= 0.5 or error_share > 0:
        return "degradation"
    return "info"


def flag_exprs(cfg: dict) -> list[pl.Expr]:
    kr = cfg["parse"]["keyword_rules"]
    out = []
    for col, rule in FLAG_RULES.items():
        rx = re.compile(kr[rule], re.I)   # Python re: lookbehind allowed
        out.append(pl.col("template").map_elements(lambda x, rx=rx: bool(rx.search(x)), return_dtype=pl.Boolean).alias(col))
    return out


def run(cfg: dict) -> dict:
    out = proc(cfg)
    df = pl.read_parquet(out / "bgl_parsed.parquet")
    mask = masker(cfg)
    raw_u = df["content"].unique(maintain_order=True).to_list()          # unique raw messages, first-seen order
    masked_u = [mask(s) for s in raw_u]
    tc = TemplateMinerConfig()
    tc.drain_sim_th, tc.drain_depth = cfg["drain"]["sim_th"], cfg["drain"]["depth"]
    tc.drain_max_children, tc.profiling_enabled = cfg["drain"]["max_children"], False
    tc.snapshot_interval_minutes = 10_000
    state = out / "drain3_state.bin"
    state.unlink(missing_ok=True)
    tm = TemplateMiner(persistence_handler=FilePersistence(str(state)), config=tc)
    m2c = {m: tm.add_log_message(m)["cluster_id"] for m in dict.fromkeys(masked_u)}
    tm.save_state("final")                                                  # FR-D1-06: save the Drain3 state
    final = {c.cluster_id: c.get_template() for c in tm.drain.clusters}     # read AFTER the pass: templates generalise as lines merge
    ev = pl.DataFrame({"content": raw_u, "event_id": [m2c[m] for m in masked_u]}, schema={"content": pl.String, "event_id": pl.Int32})
    st = df.join(ev, on="content", how="left", maintain_order="left")
    assert st["event_id"].null_count() == 0, "DR-Q4: null event_id"
    cols = ["line_id", "seq", "epoch", "ts", "node", "rack", "midplane", "nodecard", "type", "component", "level", "is_error", "event_id", "content"]
    st = st.select(cols).sort("seq")
    st.write_parquet(out / "bgl_structured.parquet", row_group_size=250_000)

    fatal, warn = cfg["parse"]["fatal_levels"], cfg["parse"]["warning_levels"]
    t = (st.group_by("event_id").agg(
            pl.len().alias("n_lines"), pl.col("ts").min().alias("first_seen"), pl.col("ts").max().alias("last_seen"),
            pl.col("node").n_unique().cast(pl.Int32).alias("n_nodes"), pl.col("component").mode().first().alias("top_component"),
            pl.col("is_error").mean().alias("error_share"), pl.col("level").is_in(fatal).mean().alias("fatal_share"),
            pl.col("level").is_in(warn).mean().alias("warning_share"), pl.col("level").mode().first().alias("top_level"),
            pl.col("content").first().alias("example"))
         .with_columns(pl.col("event_id").replace_strict(final, return_dtype=pl.String).alias("template"))
         .sort("n_lines", descending=True)
         .with_columns(flag_exprs(cfg))
         .with_columns((pl.col("template").str.strip_chars() == "").alias("is_noise")))   # slide step 2 "remove noise": flagged, kept for row counts

    # names: LLM for the top-N templates when a provider is configured (cached), rules otherwise (FR-D1-07)
    names, sevs, src = [], [], []
    top_n = cfg["llm"]["top_templates"]
    rows = list(t.iter_rows(named=True))
    ask = [i for i, r in enumerate(rows[:top_n]) if not r["is_noise"]]
    llm_names = dict(zip(ask, llm.name_templates(cfg, [rows[i]["template"] for i in ask])))
    for i, r in enumerate(rows):
        if r["is_noise"]:
            names.append("(empty message)"), sevs.append("info"), src.append("rules")
            continue
        got = llm_names.get(i)
        names.append((got or {}).get("name") or rule_name(r["template"]))
        sevs.append((got or {}).get("severity_class") or rule_severity(r["error_share"], r["fatal_share"], r["is_corrected_err"],
                                                                       r["is_retry_timeout"], r["warning_share"]))
        src.append("llm" if got else "rules")
    t = t.with_columns(pl.Series("name", names, pl.String), pl.Series("severity_class", sevs, pl.String), pl.Series("name_source", src, pl.String))
    t.write_parquet(out / "templates.parquet")

    # keyword-flag review list (SRS 4.4: verify the rules against the real templates)
    lines = ["# Keyword flag review", "", f"config_hash `{cfg['config_hash']}`. Every template matched by each keyword rule. "
             "Edit `parse.keyword_rules` in config/bgl.yaml if a row is wrong.", ""]
    for col, rule in FLAG_RULES.items():
        sub = t.filter(pl.col(col))
        lines += [f"## {col} (rule `{rule}`): {sub.height} templates, {int(sub['n_lines'].sum() or 0):,} lines", "",
                  "| event_id | lines | level | template |", "| --- | --- | --- | --- |"]
        lines += [f"| {r['event_id']} | {r['n_lines']:,} | {r['top_level']} | `{r['template'][:110].replace('|', '/')}` |" for r in sub.head(60).iter_rows(named=True)]
        lines.append("")
    (reports(cfg) / "keyword_flags.md").write_text("\n".join(lines), encoding="utf-8")

    info = {"unique_raw": len(raw_u), "unique_masked": len(m2c), "templates": t.height, "dr_q4_pass": t.height < 5000,
            "flagged": {c: int(t[c].sum()) for c in [*FLAG_RULES, "is_noise"]}, "llm_calls": dict(llm.CALLS)}
    print(info)
    with pl.Config(tbl_rows=25, fmt_str_lengths=100):
        print(t.select("event_id", "n_lines", "top_level", "template").head(25))
    return info
