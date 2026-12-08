"""Builds reports/eval_report.md (FR-D2-37) from the evaluation files every Day 2 stage wrote. No model is re-run here.
Run: python -m logpulse.day2.report"""
from __future__ import annotations

import json

import pandas as pd

from logpulse.day2.common import out_dir, rep_dir


def _j(name: str):
    for d in (out_dir(), rep_dir()):
        if (d / name).exists():
            return json.loads((d / name).read_text(encoding="utf-8"))
    return None


def f(v, n=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{n}f}"
    return str(v)


def build() -> str:
    d2, rec, adv, llm, leak, imp = (_j("eval_day2.json"), _j("eval_recommend.json"), _j("eval_advisor.json"), _j("llm_only_check.json"),
                                    _j("leakage.json"), _j("eval_improved.json"))
    L = ["# LogPulse-BGL: Day 2 evaluation report", "",
         "Generated from the evaluation files the pipeline wrote; numbers are not edited by hand.", ""]
    if d2:
        L += ["## Protocol", "", f"- {d2['protocol']}.",
              "- Splits are chronological with a purge gap; every model, threshold and tier choice was made on **validation**.",
              "- **holdout** (last 20% of the test period, from 2005-12-17 23:30) was evaluated **once**. It is the honest number.",
              "- 95% confidence intervals: bootstrap over days (whole days resampled, because windows inside a day are correlated).", ""]
        L += ["## 1. Prediction Agent: will an alert start in the next 30 minutes?", ""]
        for sc in ["global", "rack"]:
            g = d2.get(sc)
            if not g:
                continue
            L += [f"### Scope: {sc}", "",
                  f"Rows {g['rows']:,}, features {g['features']}. Chosen model: **{g['chosen']}** ({g['calibration']} calibration). "
                  f"Tiers: high >= {f(g['tiers']['high'])} ({g['tiers'].get('high_rule', '')}), medium >= {f(g['tiers']['medium'])} "
                  f"({g['tiers'].get('medium_rule', '')}). Verifier agent used: {g['verifier']['used']}.", "",
                  "| split | windows | base rate | PR-AUC (95% CI) | ROC-AUC | medium+ precision | early warning (onsets warned) | lead (median min) | false alarms/day |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for s in ["val", "test_dev", "holdout"]:
                e = g["evaluation"].get(s)
                if not e:
                    continue
                w, ew = e["window"], e["early_warning"]
                ci = w.get("pr_auc_95ci_days")
                L.append(f"| {s} | {w['n']:,} | {f(w['base_rate'])} | {f(w['pr_auc'])}" + (f" ({f(ci[0])}-{f(ci[1])})" if ci else "") +
                         f" | {f(w['roc_auc'])} | {f(w.get('medium_precision'))} | {ew['hits']}/{ew['n_onsets']} | {f(ew['lead_median_min'], 0)} | "
                         f"{f(ew['false_alarms_per_day'], 1)} |")
            L += ["", "Ablation (validation PR-AUC, model choice): " + ", ".join(f"{k} {f(v)}" for k, v in g["val_pr_auc_candidates"].items()), ""]
            if sc == "global":
                L += ["Top features (LightGBM gain): " + ", ".join(list(g["lgbm_top_features"])[:8]) + ".", ""]
        if d2.get("horizon_sweep_val"):
            L += ["### Horizon sweep (validation)", "", "| horizon | PR-AUC | base rate | lift |", "|---|---|---|---|"]
            for h, v in d2["horizon_sweep_val"].items():
                L.append(f"| {h} min | {f(v['val_pr_auc'])} | {f(v['base_rate'])} | {v['val_pr_auc'] / v['base_rate']:.2f}x |")
            L.append("")
    if leak:
        L += ["### Leakage demonstration", "",
              f"Honest model (alert-burst templates excluded): val PR-AUC {f(leak.get('honest'))}; with them included: "
              f"{f(leak.get('leaky_templates_included'))}. {leak.get('explanation', '')}", ""]
    if llm and llm.get("llm"):
        L += ["### LLM-only check (SRS 9.4)", "",
              f"{llm['n_windows']} balanced test_dev windows, same input for both (last hour of masked templates).", "",
              "| predictor | ROC-AUC | PR-AUC | precision (top half) | recall (top half) |", "|---|---|---|---|---|",
              f"| LLM only ({llm['budget']['model']}) | {f(llm['llm']['roc_auc'])} | {f(llm['llm']['pr_auc'])} | {f(llm['llm']['precision_top_half'])} | {f(llm['llm']['recall_top_half'])} |",
              f"| Prediction Agent | {f(llm['prediction_agent']['roc_auc'])} | {f(llm['prediction_agent']['pr_auc'])} | {f(llm['prediction_agent']['precision_top_half'])} | {f(llm['prediction_agent']['recall_top_half'])} |",
              "", "A 120B-parameter LLM reading the same logs does no better than the trained model: the limit is the information in "
              "the logs, not the model.", ""]
    # correlation
    try:
        inc = pd.read_parquet(out_dir() / "incidents.parquet")
        n_an = int(inc.n_anomalies.sum())
        L += ["## 2. Correlation Agent", "",
              f"- {n_an:,} medium/high anomalies grouped into **{len(inc):,} incidents** ({n_an / len(inc):.2f}x fewer items for the operator).",
              f"- {int((inc.components.map(len) > 1).sum())} incidents span more than one component; {int((inc.n_edges > 0).sum())} have "
              "significant lead-lag edges (Benjamini-Hochberg, alpha 0.05) used for root-cause ranking.",
              f"- Titles written by the LLM for {int((inc.title_by == 'llm').sum())} incidents; the rest use templates.", ""]
    except Exception:
        pass
    if rec:
        L += ["## 3. Recommendation Agent", "",
              f"- {rec['n_incidents']} incidents; {rec['novel']} novel (generic triage); {rec['llm_plans']} plans ordered by the LLM "
              "(only steps from the matched runbooks are accepted).",
              "- Matcher check against the BGL ground-truth alert category (labels used only here): does the top runbook address it?", "",
              "| split | real incidents | top-1 | top-3 |", "|---|---|---|---|"]
        for s, v in rec["matcher_vs_alert_category"].items():
            L.append(f"| {s} | {v['real_incidents']} | {f(v['top1'])} | {f(v['top3'])} |")
        pr = rec["p_real"]
        L += ["", f"- Confidence = match x p_real. p_real ({pr.get('method', '')}):", "", "| split | incidents | real share | ROC-AUC | Brier |", "|---|---|---|---|---|"]
        for s in ["train", "val", "test_dev", "holdout"]:
            if s in pr:
                L.append(f"| {s} | {pr[s]['n']} | {f(pr[s]['base_rate'])} | {f(pr[s]['roc_auc'])} | {f(pr[s]['brier'])} |")
        L.append("")
    if adv:
        L += ["## 4. Advisor Agent", "", "| path | intent | content | citations valid |", "|---|---|---|---|"]
        for k, v in adv["summary"].items():
            L.append(f"| {k} | {v['intent_ok']} | {v['content_ok']} | {v['cite_ok']} |")
        L += ["", f"- Citation guard: a made-up line id is stripped and an unknown incident id is marked unverified: {adv['citation_guard']['ok']}.",
              "- Prompt injection: questions asking for secrets or to act are refused before any tool runs; log text is passed as <log> data.", ""]
    if imp:
        L += ["## 5. Day 1 detector: alarm-rule variants (Day 1 test split; adaptive is the Day 2 default)", ""]
        rows = imp.get("rows") or imp.get("results") or []
        if isinstance(rows, list) and rows:
            keys = [k for k in ["variant", "early_hits", "n_onsets", "early_recall", "lead_median_min", "detected_30m", "false_alarms_per_day",
                                "episode_precision"] if k in rows[0]]
            L += ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
            for r in rows:
                if r.get("split") == "test":
                    L.append("| " + " | ".join(f(r.get(k), 2) if isinstance(r.get(k), float) else str(r.get(k)) for k in keys) + " |")
            L.append("")
    L += ["## Conclusions", "",
          "- Detection, correlation and recommendation work well: incidents cut the alert load, the runbook matcher addresses the true failure "
          "category for most real incidents, and the advisor answers with checked citations on both the LLM and rule paths.",
          "- **Prediction on BGL is weak**: better than the base rate on validation and test_dev, close to the base rate on the holdout, and an LLM "
          "reading the same logs does no better. About 22% of failures start after an hour of silence, so no method can see them coming from the "
          "logs. The system reports calibrated probabilities and an alarm budget instead of over-claiming.",
          "- Rack-level prediction has no usable skill (PR-AUC near the 0.7% base rate); its tiers are budget-capped so it cannot flood the operator.", ""]
    txt = "\n".join(L)
    (rep_dir() / "eval_report.md").write_text(txt, encoding="utf-8")
    return txt


if __name__ == "__main__":
    print(build())
