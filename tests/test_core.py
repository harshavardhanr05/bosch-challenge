"""Unit tests for the logic that silently goes wrong (SRS 12.9, NFR-12) plus the Day 1 additions of 16.4."""
import re

import numpy as np
import pandas as pd
import polars as pl
import pytest

from logpulse.adapters.bgl import FIELDS, PAT, parse_expr
from logpulse.config import load_config, proc
from logpulse.pipeline.baselines import rolling_baseline
from logpulse.pipeline.detect import fuse, tail_score
from logpulse.pipeline.onsets import _onsets
from logpulse.pipeline.templates import masker

LINES = ["- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
         "KERNDTLB 1117869872 2005.06.04 R04-M1-N4-I:J18-U11 2005-06-04-00.24.32.432192 R04-M1-N4-I:J18-U11 RAS KERNEL FATAL data TLB error interrupt",
         "- 1118000000 2005.06.05 NULL 2005-06-05-12.00.00.000001 NULL RAS APP FATAL ciod: Error reading message prefix"]
# real malformed lines from BGL.log (location '-', duplicate-location field missing or holding a message fragment)
MALFORMED = ["- 1119415930 2005.06.21 - 2005-06-21-21.52.10.214285 RAS KERNEL FATAL Kill job 20251 timed out. Block freed.",
             "- 1133928921 2005.12.06 - 2005-12-06-20.15.21.720577 0 (5438708) iar 0x00544eb8, dear 0x01fc5640 (543 RAS KERNEL INFO Kernel detected 5438714 integer alignment exceptions"]
CFG = load_config()


def test_parser_matches_all_fields():
    for line in LINES:
        m = re.match(PAT, line)
        assert m and m["epoch"].isdigit() and m["level"] in {"INFO", "FATAL"}
    assert re.match(PAT, LINES[2])["node"] == "NULL"
    assert re.match(PAT, "garbage line") is None                       # failures go to parse_errors


def test_parser_fallback_for_malformed_lines():
    df = pl.DataFrame({"raw": MALFORMED}).with_columns(parse_expr(pl.col("raw")))
    assert df["type"].to_list() == ["RAS", "RAS"]
    assert df["component"].to_list() == ["KERNEL", "KERNEL"]
    assert df["level"].to_list() == ["FATAL", "INFO"]
    assert df["content"][0].startswith("Kill job")
    ok = pl.DataFrame({"raw": LINES}).with_columns(parse_expr(pl.col("raw")))   # normal lines untouched by the fallback
    assert ok["node"][0] == "R02-M1-N0-C:J12-U11" and set(FIELDS) <= set(ok.columns)


def test_masking_rules():
    s = masker(CFG)("total of 5 ddr error(s) on R02-M1-N0 addr 0x01f3 from 10.1.2.3")
    assert s == "total of <NUM> ddr error(s) on <NODE> addr <HEX> from <IP>"


def test_keyword_rules_on_real_wording():
    kr = CFG["parse"]["keyword_rules"]
    corr, retry, restart = (re.compile(kr[k], re.I) for k in ("corrected_err", "retry_timeout", "restart"))
    assert corr.search("ddr errors detected and corrected") and not corr.search("uncorrectable error")
    assert not corr.search("0 microseconds was the maximum time for a single instance of a correctable ddr.")
    assert retry.search("Ido packet timeout") and retry.search("slept 5 seconds, retrying (1)")
    assert not retry.search("./mmcs_db_server --reconnect-blocks all --shutdown-timeout 30")
    assert restart.search("ciodb has been restarted.") and restart.search("Starting SystemController")
    assert not restart.search("data TLB error interrupt")


def test_onset_gap_logic():
    a = pl.DataFrame({"epoch": [0, 10, 20, 5000, 5010, 20000], "line_id": range(6), "label": ["A"] * 6, "rack": ["R0"] * 6})
    o = _onsets(a, "global", 1800).sort("onset_epoch")
    assert o["onset_epoch"].to_list() == [0, 5000, 20000] and o["n_alert_lines"].to_list() == [3, 2, 1]


def test_rack_onsets_are_per_rack():
    a = pl.DataFrame({"epoch": [0, 100, 200], "line_id": range(3), "label": ["A"] * 3, "rack": ["R0", "R1", "R0"]})
    o = _onsets(a, "rack", 1800)
    assert sorted(o["entity_id"].to_list()) == ["R0", "R1"]


def test_baseline_has_no_lookahead():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"e": rng.poisson(5, 600).astype(float)})
    med, mad = rolling_baseline(x, 288, 72)
    y = x.copy()
    y.iloc[400:] += 1000                                                # change the FUTURE
    med2, mad2 = rolling_baseline(y, 288, 72)
    assert np.allclose(med.iloc[:401].dropna(), med2.iloc[:401].dropna())   # window 400 itself uses only < 400
    assert np.allclose(mad.iloc[:401].dropna(), mad2.iloc[:401].dropna())


def test_tail_score_is_zero_for_normal_and_one_beyond_train_max():
    tr = np.arange(1000, dtype=float)
    s = tail_score(tr, np.array([10.0, 995.0, 5000.0]), 0.99)
    assert s[0] == 0 and 0 < s[1] < 1 and s[2] == 1


def _frame(rows):
    d = pd.DataFrame(rows)
    for c, v in (("z_lines", 0.0), ("z_err", 0.0), ("z_new", 0.0), ("z_corr", 0.0), ("z_rt", 0.0), ("n_new_templates", 0)):
        if c not in d:
            d[c] = v
    return d


def test_synthetic_new_template_raises_novelty_and_persistence_uses_active_windows():
    # quiet entity, then a planted never-seen template in two consecutive ACTIVE windows separated by a collection gap
    d = _frame({"window_id": [10, 11, 50], "entity_type": ["global"] * 3, "entity_id": ["all"] * 3,
                "s_stat": [0.0, 1.0, 1.0], "s_iforest": [0.0, 0.0, 0.0], "s_seq": [0.0, 1.0, 1.0],
                "s_novelty": [0.0, 1.0, 1.0], "n_new_templates": [0, 2, 2], "z_err": [0.0, 4.0, 4.0]})
    rank = {10: 0, 11: 1, 50: 2}                                         # windows 12..49 are gaps
    f = fuse(d, CFG, rank).set_index("window_id")
    assert f.loc[11, "score_fused"] > 0 and f.loc[11, "n_signals"] >= 2
    assert bool(f.loc[50, "persistent"])                                 # previous ACTIVE window (11) was active
    assert f.loc[50, "severity"] in ("medium", "high")


def test_volume_only_spike_is_capped_low():
    d = _frame({"window_id": [1, 2, 3], "entity_type": ["global"] * 3, "entity_id": ["all"] * 3,
                "s_stat": [1.0, 1.0, 1.0], "s_iforest": [1.0, 1.0, 1.0], "s_seq": [0.0, 0.0, 0.0], "s_novelty": [0.0, 0.0, 0.0],
                "z_lines": [50.0, 50.0, 50.0]})
    f = fuse(d, CFG, {1: 0, 2: 1, 3: 2})
    assert (f.severity == "low").all() and (f.loc[f.persistent, "cap_reason"] == "volume only").all()


# ---- tests on the real pipeline outputs (skipped until `python -m logpulse.run day1` has run) ----
needs_data = pytest.mark.skipif(not (proc(CFG) / "anomalies.parquet").exists(), reason="run the Day 1 pipeline first")


@needs_data
def test_services_envelope_and_injection_guard():
    from logpulse.services import get_anomalies, get_evidence, query_metrics, search_templates
    r = get_anomalies(min_severity="medium", limit=5)
    assert r["ok"] and r["data"] and all(a.evidence_line_ids for a in r["data"])
    a = r["data"][0]
    ev = get_evidence(a.evidence_line_ids)
    assert ev["ok"] and {e["line_id"] for e in ev["data"]} == set(a.evidence_line_ids)
    assert not get_evidence(["1; DROP TABLE x"])["ok"]                   # injection attempt rejected
    assert not query_metrics("global", "all", "n_lines; DROP TABLE x")["ok"]
    assert query_metrics("global", "all", "n_corrected", start=a.window_id - 5, end=a.window_id)["ok"]
    assert search_templates("corrected", 3)["ok"]
    assert len(get_evidence(list(range(500)))["data"]) <= 50             # capped


@needs_data
def test_log_analysis_agent_one_week_under_10s():
    import time
    from logpulse.agents.log_analysis import LogAnalysisAgent
    t = time.time()
    res = LogAnalysisAgent().analyse(("2005-11-15", "2005-11-22"))
    assert time.time() - t < 10
    assert res.trace and all(s.tool for s in res.trace)
    assert all(a.evidence_line_ids for a in res.anomalies)


@needs_data
def test_restart_counts_reconcile():
    out = proc(CFG)
    f = pl.read_parquet(out / "window_features_5m.parquet").filter(pl.col("entity_type") == "global")
    flagged = (pl.scan_parquet(out / "bgl_structured.parquet").join(pl.scan_parquet(out / "templates.parquet").select("event_id", "is_restart"), on="event_id")
               .select(pl.col("is_restart").sum()).collect().item())
    assert int(f["n_restart"].sum()) == int(flagged)


@needs_data
def test_no_label_columns_outside_labels_file():
    out = proc(CFG)
    for p in out.glob("*.parquet"):
        if p.name not in ("bgl_labels.parquet", "onsets.parquet", "event_categories.parquet"):
            assert not {"label", "is_alert"} & set(pl.read_parquet_schema(p)), p.name


def test_timeout_spike_is_not_volume_only():
    # lines AND the response-time proxy spike together: must not be capped as a normal volume spike
    d = _frame({"window_id": [1, 2, 3], "entity_type": ["global"] * 3, "entity_id": ["all"] * 3,
                "s_stat": [1.0, 1.0, 1.0], "s_iforest": [1.0, 1.0, 1.0], "s_seq": [0.0, 0.0, 0.0], "s_novelty": [0.0, 0.0, 0.0],
                "z_lines": [50.0, 50.0, 50.0], "z_rt": [9.0, 9.0, 9.0]})
    f = fuse(d, CFG, {1: 0, 2: 1, 3: 2})
    assert not f.only_volume.any() and (f.loc[f.persistent, "cap_reason"] == "passed").all()


def test_llm_degrades_gracefully(monkeypatch):
    from logpulse import llm
    monkeypatch.setenv("LLM_PROVIDER", "cerebras")
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    assert llm.provider(CFG) == "none" and llm.complete(CFG, "hi") is None and llm.name_template(CFG, "x <NUM>") is None
    assert llm.parse_json('Sure! ```json\n{"name": "a", "severity_class": "info"}\n```') =={"name": "a", "severity_class": "info"}


@needs_data
def test_empty_message_template_is_flagged_noise():
    t = pl.read_parquet(proc(CFG) / "templates.parquet")
    noise = t.filter(pl.col("is_noise"))
    assert noise.height >= 1 and (noise["template"].str.strip_chars() == "").all()
    assert not pl.read_parquet(proc(CFG) / "key_events.parquet")["event_id"].is_in(noise["event_id"].implode()).any()
