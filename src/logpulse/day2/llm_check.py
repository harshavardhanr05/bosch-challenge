"""LLM-only check (SRS 9.4): can a large language model, shown the same last hour of logs, predict a failure better than the
trained Prediction Agent? 100 test_dev windows (50 with a global alert onset in the next 30 min, 50 without; holdout untouched),
20 per call -> 5 calls, cached. The LLM sees masked template names and counts per 5 minutes, never the labels and never the
leaky (alert-burst) templates. Writes reports/llm_only_check.json.
Run: python -m logpulse.day2.llm_check"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from logpulse.day2.common import LLMBudget, cfg1, d2cfg, dump_json, onsets, out_dir, rep_dir


def run(n: int | None = None, seed: int = 7) -> dict:
    n = n or d2cfg()["llm"]["llm_only_check_windows"]
    W, H = cfg1()["windows"]["primary_s"], d2cfg()["predict"]["horizon_minutes"] * 60
    pr = pd.read_parquet(out_dir() / "predictions.parquet", columns=["window_id", "entity_type", "prob", "risk_tier", "split2"])
    pr = pr[(pr.entity_type == "global") & (pr.split2 == "test_dev")].reset_index(drop=True)
    oe = np.sort(onsets("global").onset_epoch.to_numpy())
    end = (pr.window_id.to_numpy() + 1) * W
    k = np.searchsorted(oe, end, side="right")
    nxt = np.where(k < len(oe), oe[np.minimum(k, len(oe) - 1)], np.inf)
    pr["y"] = ((nxt > end) & (nxt <= end + H)).astype(int)
    rng = np.random.default_rng(seed)
    pos = rng.choice(np.nonzero(pr.y.to_numpy() == 1)[0], n // 2, replace=False)
    neg = rng.choice(np.nonzero(pr.y.to_numpy() == 0)[0], n - n // 2, replace=False)
    S = pr.iloc[rng.permutation(np.r_[pos, neg])].reset_index(drop=True)

    leaky = set(json.loads((out_dir() / "leaky_templates.json").read_text()))
    tc = pd.read_parquet(out_dir() / "template_counts_5m.parquet")
    tc = tc[(tc.entity_type == "global") & ~tc.event_id.isin(leaky)]
    names = pd.read_parquet(out_dir() / "templates.parquet", columns=["event_id", "name"]).set_index("event_id").name.to_dict()
    tc = tc.set_index("window_id")

    def summary(w: int) -> str:
        d = tc.loc[tc.index.isin(range(w - 11, w + 1))]
        if d.empty:
            return "no log lines in the last hour"
        g = d.groupby("event_id")["count"].sum().sort_values(ascending=False).head(8)
        last = d[d.index == w].groupby("event_id")["count"].sum()
        return "; ".join(f"{names.get(int(e), e)} x{int(c)} (last 5 min {int(last.get(e, 0))})" for e, c in g.items())

    budget = LLMBudget(n // 20 + 2)
    llm_p = np.full(len(S), np.nan)
    for b in range(0, len(S), 20):
        chunk = S.iloc[b:b + 20]
        listing = "\n".join(f"{i + 1}. {summary(int(r.window_id))}" for i, r in enumerate(chunk.itertuples()))
        prompt = ("Each numbered item summarises the last 60 minutes of Blue Gene/L supercomputer logs (template name x count). "
                  "For each, give the probability (0-1) that a FATAL/FAILURE alert starts somewhere on the system in the next 30 minutes. "
                  'Reply as JSON {"items": [{"i": 1, "p": 0.1}, ...]}, one item per summary.\n<log>\n' + listing + "\n</log>")
        js = budget.ask_json(prompt) or {}
        for it in js.get("items", []) if isinstance(js, dict) else []:
            try:
                i, p = int(it["i"]) - 1, float(it["p"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= i < len(chunk):
                llm_p[b + i] = min(max(p, 0.0), 1.0)
    ok = ~np.isnan(llm_p)
    y, m = S.y.to_numpy(), S.prob.to_numpy()

    def scores(p, mask):
        yy, pp = y[mask], p[mask]
        flag = pp >= np.median(pp)                          # same alarm count for both: flag the top half
        return {"roc_auc": round(float(roc_auc_score(yy, pp)), 3), "pr_auc": round(float(average_precision_score(yy, pp)), 3),
                "precision_top_half": round(float(yy[flag].mean()), 3), "recall_top_half": round(float(flag[yy == 1].mean()), 3)}
    out = {"n_windows": int(len(S)), "answered_by_llm": int(ok.sum()), "positives": int(y.sum()), "split": "test_dev (balanced sample)",
           "llm": scores(llm_p, ok) if ok.sum() > 10 and len(set(y[ok])) == 2 else None,
           "prediction_agent": scores(m, ok) if ok.sum() > 10 else None, "budget": budget.status(),
           "note": "Balanced 50/50 sample, so PR-AUC base rate is 0.5 here (not the real 8%). Same windows for both."}
    dump_json(rep_dir() / "llm_only_check.json", out)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    run()
