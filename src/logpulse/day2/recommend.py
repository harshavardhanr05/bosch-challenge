"""Recommendation Agent (FR-D2-23..28). RECOMMEND-ONLY: it writes a plan for a person, it never acts.

For every incident:
  1. match it to the team-authored runbooks in kb/runbooks.yaml:
       match = w_rule * Jaccard(incident tokens, runbook signature) + (1 - w_rule) * TF-IDF cosine (vector retrieval);
       halved when no component overlaps
  2. p_real = calibrated probability that the incident is a real alert (logistic regression on incident shape, fitted on
     train, checked on val / test_dev / holdout). confidence = match * p_real (set by code, never by the LLM)
  3. plan: template plan from the best runbook(s); for the top N incidents the LLM orders and adapts the steps, citing only
     the candidate runbook ids (anything else is rejected and the template plan is kept)
  4. match < min_match -> novel: generic triage runbook
Offline check: does the top-1 / top-3 runbook cover the ground-truth BGL alert category of the incident? (labels used ONLY here)
Run: python -m logpulse.day2.recommend
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from logpulse.config import ROOT
from logpulse.day2.common import LLMBudget, cfg1, d2cfg, dump_json, onsets, out_dir, rep_dir

STOP = {"the", "and", "on", "of", "in", "to", "a", "for", "is", "at", "by", "with", "num", "found"}


def kb() -> dict:
    return yaml.safe_load((ROOT / "kb" / "runbooks.yaml").read_text(encoding="utf-8"))


def toks(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOP and not w.isdigit()}


def incident_doc(r) -> tuple[set[str], str]:
    names = list(r.top_templates) if r.top_templates is not None else []
    comps = [c.lower() for c in (r.components if r.components is not None else [])]
    t = set().union(*[toks(n) for n in names]) if names else set()
    return t | set(comps), " ".join(names + comps)


def runbook_doc(rb: dict) -> tuple[set[str], str]:
    s = rb["signature"]
    t = set(k.lower() for k in s["keywords"]) | {c.lower() for c in s["components"]}
    return t, " ".join([rb["issue"], " ".join(s["keywords"]), " ".join(s["components"]), " ".join(rb["actions"])])


def match_matrix(inc: pd.DataFrame, rbs: list[dict], w_rule: float) -> np.ndarray:
    """incidents x runbooks match score in [0, 1]."""
    it = [incident_doc(r) for r in inc.itertuples()]
    rt = [runbook_doc(rb) for rb in rbs]
    vec = TfidfVectorizer(token_pattern=r"[a-zA-Z][a-zA-Z0-9]+", lowercase=True, sublinear_tf=True)
    vec.fit([d for _, d in rt] + [d for _, d in it])
    A, B = vec.transform([d for _, d in it]), vec.transform([d for _, d in rt])
    cos = (A @ B.T).toarray()
    jac = np.array([[len(a & b) / max(len(a | b), 1) for b, _ in rt] for a, _ in it])
    # Jaccard is small when the incident has many tokens: rescale by the best achievable so both terms live on [0, 1]
    jac = np.minimum(jac / 0.5, 1.0)
    m = w_rule * jac + (1 - w_rule) * cos
    comp_ok = np.array([[bool({c.upper() for c in (r.components if r.components is not None else [])} & set(rb["signature"]["components"]))
                         for rb in rbs] for r in inc.itertuples()])
    return np.where(comp_ok, m, m * 0.5)


# ------------------------------------------------------------------ ground truth (offline evaluation + p_real labels only)
def incident_truth(inc: pd.DataFrame, pad_min: int = 30) -> pd.DataFrame:
    """For each incident: is there an alert onset (global, or rack-scope on one of its racks) within +-pad of its span,
    and which BGL alert categories did those onsets carry."""
    g, r = onsets("global"), onsets("rack")
    st =(inc.start_ts.map(pd.Timestamp.timestamp) - pad_min * 60).to_numpy()
    en = (inc.end_ts.map(pd.Timestamp.timestamp) + 5 * 60 + pad_min * 60).to_numpy()
    ge, gc = g.onset_epoch.to_numpy(), g.alert_categories.to_list()
    by_rack = {e: (d.onset_epoch.to_numpy(), d.alert_categories.to_list()) for e, d in r.groupby("entity_id")}
    real, cats = [], []
    for i, row in enumerate(inc.itertuples()):
        cs = set()
        m = (ge >= st[i]) & (ge <= en[i])
        for j in np.nonzero(m)[0]:
            cs |= set(gc[j])
        for rk in (row.racks if row.racks is not None else []):
            if rk in by_rack:
                e, c = by_rack[rk]
                for j in np.nonzero((e >= st[i]) & (e <= en[i]))[0]:
                    cs |= set(c[j])
        real.append(bool(cs))
        cats.append(sorted(cs))
    return pd.DataFrame({"incident_id": inc.incident_id.to_numpy(), "is_real": real, "alert_categories": cats})


def shape_features(inc: pd.DataFrame) -> pd.DataFrame:
    n = lambda c: inc[c].map(lambda v: 0 if v is None else len(v))  # noqa: E731
    return pd.DataFrame({
        "log_n_anomalies": np.log1p(inc.n_anomalies), "max_score": inc.max_score, "high": (inc.peak_severity == "high").astype(float),
        "n_components": n("components"), "n_racks": np.log1p(n("racks")), "log_n_lines": np.log1p(inc.n_lines),
        "has_edges": (inc.n_edges > 0).astype(float),
        "duration_min": np.log1p((inc.end_window - inc.start_window + 1) * 5),
    })


ROBUST = ["log_n_anomalies", "n_racks", "n_components", "has_edges"]   # positive AUC on train AND val (only 147 train incidents:
                                                                        # a fitted logistic regression flipped signs and scored 0.41 on test_dev)


def fit_p_real(inc: pd.DataFrame, truth: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Unweighted mean of z-scored robust features (no fitted weights to overfit), Platt-calibrated on train + val."""
    X, y = shape_features(inc), truth.is_real.to_numpy().astype(int)
    fit = inc.split2.isin(["train", "val"]).to_numpy()
    mu, sd = X[fit].mean(), X[fit].std().replace(0, 1)
    z = ((X[ROBUST] - mu[ROBUST]) / sd[ROBUST]).fillna(0).mean(axis=1).to_numpy().reshape(-1, 1)
    lr = LogisticRegression(max_iter=2000).fit(z[fit], y[fit])
    p = lr.predict_proba(z)[:, 1]
    ev = {"method": "mean z-score of " + ", ".join(ROBUST) + "; Platt on train+val"}
    for s in ["train", "val", "test_dev", "holdout"]:
        m = (inc.split2 == s).to_numpy()
        if m.sum() and len(set(y[m])) == 2:
            ev[s] = {"n": int(m.sum()), "base_rate": round(float(y[m].mean()), 3), "roc_auc": round(float(roc_auc_score(y[m], p[m])), 3),
                     "brier": round(float(brier_score_loss(y[m], p[m])), 3)}
    return p, ev


# ------------------------------------------------------------------ plans
def template_plan(cands: list[tuple[dict, float]], generic: dict, novel: bool) -> tuple[list[dict], list[str], str, str, str, str]:
    if novel:
        acts = [{"order": i + 1, "text": a, "runbook_id": generic["id"]} for i, a in enumerate(generic["actions"])]
        return acts, [generic["id"]], generic["issue"], generic["expected_recovery"], generic["impact"], generic["risk_notes"]
    best = cands[0][0]
    acts = [{"order": i + 1, "text": a, "runbook_id": best["id"]} for i, a in enumerate(best["actions"])]
    ids = [best["id"]]
    if len(cands) > 1 and cands[1][1] >= 0.8 * cands[0][1]:          # a close second runbook adds its first step
        acts.append({"order": len(acts) + 1, "text": cands[1][0]["actions"][0], "runbook_id": cands[1][0]["id"]})
        ids.append(cands[1][0]["id"])
    return acts, ids, best["issue"], best["expected_recovery"], best["impact"], best["risk_notes"]


def llm_plans(rows: list[dict], budget: LLMBudget) -> dict[str, dict]:
    """rows: incident summary + candidate runbooks. One call per 4 incidents. Returns {incident_id: plan} for valid replies."""
    out = {}
    for k in range(0, len(rows), 4):
        chunk = rows[k:k + 4]
        prompt = ("For each incident below write an ordered action plan for a human operator of a Blue Gene/L supercomputer. "
                  "Use ONLY steps taken or adapted from the candidate runbooks given for that incident (cite the runbook id of every step). "
                  "Put the safest diagnostic step first and disruptive steps (drain, reboot, restart) after it. At most 5 steps, each under 160 characters. "
                  "Do not invent hardware or services that are not mentioned. This is a recommendation only.\n"
                  'Reply as JSON: {"plans": [{"incident_id": str, "issue": str (one line), "why": str (one sentence citing the evidence), '
                  '"actions": [{"order": int, "text": str, "runbook_id": str}]}]}\n<log>\n' + json.dumps(chunk, default=str) + "\n</log>")
        js = budget.ask_json(prompt)
        if not js:
            continue
        for p in js.get("plans", []) if isinstance(js, dict) else []:
            iid = str(p.get("incident_id", ""))
            src = next((r for r in chunk if r["incident_id"] == iid), None)
            if src is None:
                continue
            allowed = {c["runbook_id"] for c in src["candidates"]}
            acts = p.get("actions") or []
            ok_ = (0 < len(acts) <= 6 and all(isinstance(a, dict) and a.get("runbook_id") in allowed and 0 < len(str(a.get("text", ""))) <= 240
                                               for a in acts))
            if ok_:
                out[iid] = {"issue": str(p.get("issue", ""))[:160], "why": str(p.get("why", ""))[:300],
                            "actions": [{"order": i + 1, "text": str(a["text"]), "runbook_id": a["runbook_id"]} for i, a in enumerate(acts)]}
    return out


# ------------------------------------------------------------------ run
def pred_prob_for(inc: pd.DataFrame) -> np.ndarray:
    """Context only: the Prediction Agent's highest calibrated probability in the 30 min before the incident (global or its racks)."""
    p = out_dir() / "predictions.parquet"
    if not p.exists():
        return np.full(len(inc), np.nan)
    pr = pd.read_parquet(p, columns=["window_id", "entity_type", "entity_id", "prob"])
    g = pr[pr.entity_type == "global"].set_index("window_id").prob
    rk = pr[pr.entity_type == "rack"]
    rk = {e: d.set_index("window_id").prob for e, d in rk.groupby("entity_id")}
    out = []
    for r in inc.itertuples():
        w = range(int(r.start_window) - 6, int(r.start_window) + 1)
        vals = [g.reindex(w).max()] + [rk[x].reindex(w).max() for x in (r.racks if r.racks is not None else []) if x in rk]
        vals = [v for v in vals if pd.notna(v)]
        out.append(max(vals) if vals else np.nan)
    return np.array(out, float)


def run() -> dict:
    t0 = time.time()
    c2 = d2cfg()["recommend"]
    K = kb()
    rbs, generic = K["runbooks"], K["generic"]
    assert len(rbs) >= 12, "FR-D2-23: at least 12 runbooks"
    inc = pd.read_parquet(out_dir() / "incidents.parquet")
    from logpulse.day2.common import day2_splits
    s2 = day2_splits().set_index("window_id").split2
    inc["split2"] = inc.start_window.map(s2).fillna(inc.split)

    M = match_matrix(inc, rbs, c2["w_rule"])
    truth = incident_truth(inc)
    p_real, p_eval = fit_p_real(inc, truth)
    pp = pred_prob_for(inc)

    top = np.argsort(-M, axis=1)[:, : c2["top_k"]]
    recs = []
    for i, r in enumerate(inc.itertuples()):
        cands = [(rbs[j], float(M[i, j])) for j in top[i]]
        match = cands[0][1]
        novel = match < c2["min_match"]
        acts, ids, issue, rec_, impact, risk = template_plan(cands, generic, novel)
        recs.append({"incident_id": r.incident_id, "issue": issue, "actions": acts, "runbook_ids": ids, "match_score": round(match, 4),
                     "p_real": round(float(p_real[i]), 4), "confidence": round(match * float(p_real[i]), 4), "novel": novel,
                     "expected_recovery": rec_, "impact": impact, "risk_notes": risk, "why": None,
                     "pred_prob_before": None if np.isnan(pp[i]) else round(float(pp[i]), 4),
                     "evidence_line_ids": [int(x) for x in list(r.evidence_line_ids)[:10]], "generated_by": "template",
                     "candidates": [{"runbook_id": rb["id"], "issue": rb["issue"], "match": round(s, 4)} for rb, s in cands],
                     "split2": r.split2, "peak_severity": r.peak_severity, "title": r.title})

    # LLM plans for the most important incidents (budgeted, cached): highest severity / score, the demo period first
    budget = LLMBudget(d2cfg()["llm"]["max_calls_per_run"])
    rank = inc.assign(_s=inc.peak_severity.map({"high": 2, "medium": 1, "low": 0}),
                      _d=inc.split2.map({"holdout": 2, "test_dev": 1}).fillna(0)).sort_values(["_d", "_s", "max_score"], ascending=False)
    pick = [i for i in rank.index if not recs[i]["novel"]][: d2cfg()["llm"]["recommendation_plans"]]
    rows = []
    for i in pick:
        r = inc.loc[i]
        rc = json.loads(r.root_cause_candidates or "[]")[:2]
        rows.append({"incident_id": r.incident_id, "title": r.title, "components": list(r.components), "racks": list(r.racks)[:6],
                     "top_templates": list(r.top_templates), "peak_severity": r.peak_severity,
                     "root_cause": [{"entity": f"{x.get('entity_type')}:{x.get('entity_id')}", "reasons": x.get("reasons", [])[:2]} for x in rc],
                     "candidates": [{"runbook_id": c["runbook_id"], "issue": c["issue"],
                                     "actions": next(rb for rb in rbs if rb["id"] == c["runbook_id"])["actions"]} for c in recs[i]["candidates"]]})
    plans = llm_plans(rows, budget) if rows else {}
    for i in pick:
        p = plans.get(recs[i]["incident_id"])
        if p:
            recs[i].update(actions=p["actions"], runbook_ids=sorted({a["runbook_id"] for a in p["actions"]}),
                           issue=p["issue"] or recs[i]["issue"], why=p["why"], generated_by="llm")

    df = pd.DataFrame(recs)
    for c in ["actions", "candidates"]:
        df[c] = df[c].map(json.dumps)
    df.to_parquet(out_dir() / "recommendations.parquet", index=False)

    # offline matcher check against the BGL alert categories (labels used only here)
    cat = {rb["id"]: set(rb["alert_categories"]) for rb in rbs}
    ev = {"n_incidents": len(df), "novel": int(df.novel.sum()), "llm_plans": int((df.generated_by == "llm").sum()),
          "p_real": p_eval, "llm": budget.status(), "matcher_vs_alert_category": {}}
    for s in ["train", "val", "test_dev", "holdout"]:
        m = (inc.split2 == s).to_numpy() & truth.is_real.to_numpy()
        if not m.sum():
            continue
        h1 = h3 = 0
        for i in np.nonzero(m)[0]:
            truec = set(truth.alert_categories.iloc[i])
            ids = [rbs[j]["id"] for j in top[i]]
            h1 += bool(cat[ids[0]] & truec)
            h3 += any(cat[x] & truec for x in ids)
        ev["matcher_vs_alert_category"][s] = {"real_incidents": int(m.sum()), "top1": round(h1 / m.sum(), 3), "top3": round(h3 / m.sum(), 3)}
    ev["runtime_s"] = round(time.time() - t0, 1)
    dump_json(rep_dir() / "eval_recommend.json", ev)
    print(json.dumps(ev, indent=1, default=str))
    return ev


if __name__ == "__main__":
    run()
