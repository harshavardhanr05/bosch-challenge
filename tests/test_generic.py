"""Generic adapter: plan verification, semantic parser checks, window choice, session timing (synthetic data, no LLM)."""
import numpy as np
import pandas as pd

from logpulse.dynparse import relaxations, semantic_problems, verify
from logpulse.generic.pipeline import choose_window, session_detect, session_features
from logpulse.generic.plan import heuristic_categories, verify_plan


def _df(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"level": rng.choice(["INFO", "ERROR"], n, p=[0.9, 0.1]), "node": [f"R{i % 8:02d}-M{i % 2}-N{i % 5}" for i in range(n)],
                         "label": np.where(rng.uniform(size=n) < 0.05, "ALERT", "-"), "event_id": rng.integers(1, 5, n),
                         "message": [f"request took time: {x:.2f}" for x in rng.uniform(0.1, 2, n)]})


def test_semantic_check_catches_shifted_groups():
    rows = [{"level": w, "message": "cache error corrected"} for w in ["instruction", "data", "ddr", "cache", "torus", "tree", "link",
                                                                        "node", "kernel", "job", "ciod", "lustre", "power", "fan"] * 3]
    assert semantic_problems({"level": "level", "message": "message"}, rows)
    ok = [{"level": l, "message": "instruction cache parity error corrected"} for l in ["INFO", "ERROR", "FATAL"] * 10]
    assert not semantic_problems({"level": "level", "message": "message"}, ok)


def test_relaxation_admits_empty_message_and_new_level():
    spec = {"regex": r"^(?P<ts>\d+) (?P<level>INFO|ERROR)\s+(?P<message>.*)$", "roles": {"ts": "epoch", "level": "level", "message": "message"}}
    lines = ["1 INFO ok", "2 FAILURE disk gone", "3 ERROR"]
    best = max(relaxations(spec), key=lambda s: verify(s, lines)["match_rate"])
    assert verify(best, lines)["match_rate"] == 1.0


def test_plan_verification_rejects_bad_proposals():
    df, tpl = _df(), pd.DataFrame({"event_id": [1, 2, 3, 4], "template": ["request took time: <NUM>"] * 4, "n_lines": [100] * 4})
    raw = {"label": {"field": "label", "normal_values": ["-"]}, "severity": {"INFO": "info", "ERROR": "error", "BOGUS": "fatal"},
           "entities": [{"field": "node", "kind": "node", "hierarchy": [{"name": "rack", "regex": r"^(R\d+)"}, {"name": "bad", "regex": r"(\d"}]},
                        {"field": "nope", "kind": "x", "hierarchy": []}],
           "numeric": [{"name": "latency", "template_ids": [1, 2], "regex": r"time: ([\d.]+)", "meaning": "latency"},
                       {"name": "broken", "template_ids": [1], "regex": r"no (\d+) here", "meaning": "count"}]}
    plan, rej = verify_plan(raw, df, tpl)
    assert plan["label"]["field"] == "label" and plan["severity"]["ERROR"] == "error"
    assert [h["name"] for h in plan["entities"][0]["hierarchy"]] == ["rack"]
    assert [n["name"] for n in plan["numeric"]] == ["latency"]
    assert any("BOGUS" in r for r in rej) and any("nope" in r for r in rej) and any("broken" in r for r in rej)


def test_keyword_categories():
    t = pd.DataFrame({"event_id": [1, 2, 3], "template": ["kernel panic on node <NUM>", "ddr error corrected", "job started"], "n_lines": [1, 1, 1]})
    c = heuristic_categories(t)
    assert c[1]["category"] == "failure" and c[2]["category"] == "corrected_error" and c[3]["category"] == "restart_lifecycle"


def test_window_choice_has_enough_rows():
    epoch = np.sort(np.random.default_rng(1).uniform(0, 7200, 20000))   # 2 hours, ~2.8 lines/s
    W, tried = choose_window(epoch, None)
    row = next(t for t in tried if t["W"] == W)
    assert row["median_lines"] >= 10 and row["nonempty"] >= 300


def test_session_timing_finds_the_slow_one():
    rows = []
    for s in range(40):
        t = s * 100.0
        slow = 30.0 if s == 7 else 0.0
        for e, dt in [(1, 0), (2, 1.0), (3, 2.0 + slow), (4, 0.5)]:
            t += dt
            rows.append({"inst": f"i{s}", "epoch": t, "event_id": e})
    F = session_features(pd.DataFrame(rows), "inst")
    D = session_detect(F)
    assert D.score.idxmax() == "i7" and D.loc["i7", "s_timing"] == 1.0
