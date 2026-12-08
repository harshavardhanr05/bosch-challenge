"""Generic pipeline for any log converted by logpulse.dynparse:
  plan (context-aware, see plan.py) -> adaptive window size -> features per (window, entity) -> unsupervised detection
  -> prediction of the next onset -> evaluation, for three FEATURE VARIANTS so the value of context is measured, not assumed:
      baseline  : what any log gives without understanding it (line / template counts, raw level counts, novelty)
      heuristic : + keyword categories, keyword severity, cardinality-chosen entities, "key: <NUM>" metrics  (no LLM)
      llm       : + the LLM's verified plan (severity map, entity hierarchy, numeric extractors, template categories + failure flags)
Labels (a label field the plan found, or a list of anomalous entity ids) are used ONLY for evaluation.

  python -m logpulse.generic.pipeline openstack_abnormal --entity-labels data/OpenStack/anomaly_labels.txt
  python -m logpulse.generic.pipeline bgl
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from logpulse.config import ROOT
from logpulse.generic.plan import CATS, SEVS, build_plan, heuristic_categories, heuristic_plan, profile, verify_plan

WINDOWS = [10, 30, 60, 120, 300, 600, 900]
SEV_CODE = {s: i for i, s in enumerate(SEVS)}


def epoch_s(ts: pd.Series) -> np.ndarray:
    """Seconds since 1970 whatever the datetime unit (parquet gives us, pandas ns)."""
    return ts.to_numpy().astype("datetime64[ms]").astype(np.int64) / 1000.0


def slug(v) -> str:
    return re.sub(r"\W+", "_", str(v))


def _dir(name: str) -> tuple[Path, Path]:
    return ROOT / "data" / "dynparse" / name, ROOT / "data" / "generic" / name


# ------------------------------------------------------------------ load + apply the plan to every line
def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    src, _ = _dir(name)
    df = pd.read_parquet(src / "structured.parquet")
    df = df[df.ts.notna()].sort_values(["ts", "line_id"]).reset_index(drop=True)
    tpl = pd.read_parquet(src / "templates.parquet")
    spec = json.loads((src / "parse_report.json").read_text(encoding="utf-8"))["spec"]
    return df, tpl, spec


def choose_window(epoch: np.ndarray, hint: int | None) -> tuple[int, list]:
    """Smallest window with a median of >= 10 lines per non-empty window and >= 300 non-empty windows (enough rows to learn);
    the plan's hint wins among the qualifying sizes. Logged so the choice is visible."""
    tried = []
    for W in WINDOWS:
        w = (epoch // W).astype(np.int64)
        u, c = np.unique(w, return_counts=True)
        tried.append({"W": W, "nonempty": int(len(u)), "median_lines": float(np.median(c))})
    ok = [t for t in tried if t["median_lines"] >= 10 and t["nonempty"] >= 300]
    if not ok:
        ok = [max(tried, key=lambda t: min(t["nonempty"], 300) * min(t["median_lines"], 10))]
    if hint:
        best = min(ok, key=lambda t: abs(np.log(t["W"] / hint)))
    else:
        best = ok[0]
    return best["W"], tried


def annotate(df: pd.DataFrame, tpl: pd.DataFrame, plan: dict, variant: str, entity_ids: set[str] | None) -> tuple[pd.DataFrame, dict]:
    """Per-line columns the features need, by variant. Returns the frame and a description of what was used."""
    use = {"variant": variant}
    out = pd.DataFrame({"epoch": epoch_s(df.ts), "event_id": df.event_id.astype(np.int64)})
    lev = plan.get("level_field")
    # severity
    if variant == "baseline" or not lev:
        if lev:
            top = df[lev].value_counts().index[:6].tolist()
            for v in top:
                out[f"lvl_{slug(v)[:12]}"] = (df[lev] == v).astype(np.int8)
            use["raw_levels"] = [str(v) for v in top]
        out["sev"] = 0
    else:
        out["sev"] = df[lev].astype(str).map(plan["severity"]).map(SEV_CODE).fillna(0).astype(np.int8)
    # categories
    if variant != "baseline":
        cats = plan["categories"]
        cat = df.event_id.astype(str).map(lambda e: (cats.get(e) or {}).get("category", "normal"))
        fail = df.event_id.astype(str).map(lambda e: bool((cats.get(e) or {}).get("failure", False)))
        out["cat"] = pd.Categorical(cat, categories=CATS).codes.astype(np.int8)
        out["failure"] = fail.astype(np.int8)
        if not lev:                                              # no level field: severity from the category
            out["sev"] = np.where(out.failure == 1, 3, np.where(cat.isin(["error"]), 2, np.where(cat.isin(["warning", "timeout_latency"]), 1, 0)))
        # numeric metrics hidden in messages
        for n in plan.get("numeric", []):
            m = df.event_id.isin(n["template_ids"])
            v = pd.Series(np.nan, index=df.index)
            v[m] = pd.to_numeric(df.loc[m, "message"].astype(str).str.extract(n["regex"], expand=False), errors="coerce")
            out[f"num_{n['name']}"] = v.astype(np.float32)
        use["numeric"] = [n["name"] for n in plan.get("numeric", [])]
    # entities (+ hierarchy)
    ents = []
    for e in plan.get("entities", []) if variant != "baseline" else []:
        s = df[e["field"]].astype("string")
        for h in e.get("hierarchy", []):
            col = f"{e['field']}.{h['name']}"
            out[col] = s.str.extract(h["regex"], expand=False)
            ents.append(col)
        if e["n_distinct"] <= 500:
            out[e["field"]] = s
            ents.append(e["field"])
    if entity_ids:                                               # entity-label mode: the field holding those ids is always kept
        f = next((c for c in df.columns if c not in ("message", "ts", "timestamp") and df[c].dtype != "int64"
                  and df[c].astype("string").isin(entity_ids).any()), None)
        if f:
            out[f] = df[f].astype("string")
            if f not in ents:
                ents.append(f)
            use["entity_label_field"] = f
    agg_ents = sorted([c for c in ents if 2 <= out[c].nunique() <= 500], key=lambda c: out[c].nunique())[:2]
    if use.get("entity_label_field") and use["entity_label_field"] not in agg_ents:
        agg_ents.append(use["entity_label_field"])
    use["entities"] = agg_ents
    # labels (evaluation only)
    lab = plan.get("label")
    if lab and lab["field"] in df:
        s = df[lab["field"]].astype("string")
        out["y_line"] = (~(s.isna() | s.isin(lab["normal_values"]) | s.isin(["", "-", "None"]))).astype(np.int8)
        use["label"] = f"field {lab['field']} (evaluation only)"
    return out, use


# ------------------------------------------------------------------ features per (window, entity)
def features(L: pd.DataFrame, W: int, ent: str | None) -> pd.DataFrame:
    L = L.assign(wid=(L.epoch // W).astype(np.int64))
    keys = ["wid"] + ([ent] if ent else [])
    if ent:
        L = L[L[ent].notna()]
    g = L.groupby(keys, sort=True, observed=True)
    F = pd.DataFrame({"n_lines": g.size()})
    if "sev" in L and L.sev.max() > 0:
        for s, i in SEV_CODE.items():
            if i:
                F[f"n_{s}"] = (L.sev == i).astype(np.int32).groupby([L[k] for k in keys], observed=True).sum()
        F["error_rate"] = (F.get("n_error", 0) + F.get("n_fatal", 0)) / F.n_lines
    for c in [c for c in L.columns if c.startswith("lvl_")]:
        F[f"n_{c}"] = g[c].sum()
    if "cat" in L:
        oh = pd.get_dummies(pd.Categorical.from_codes(L.cat.clip(0), CATS), prefix="cat").astype(np.int32)
        oh.index = L.index
        oh = oh.drop(columns=["cat_normal"], errors="ignore")
        F = F.join(oh.join(L[keys]).groupby(keys, observed=True).sum())
        F["n_failure"] = g.failure.sum()
    for c in [c for c in L.columns if c.startswith("num_")]:
        F[f"{c}_mean"] = g[c].mean()
        F[f"{c}_max"] = g[c].max()
        F[f"{c}_n"] = g[c].count()
    # template diversity + novelty (first sighting anywhere in the log, which is causal)
    first = L.groupby("event_id").wid.min()
    L2 = L.assign(new=(L.wid.values == first.reindex(L.event_id).values).astype(np.int8))
    tc = L2.groupby(keys + ["event_id"], observed=True).size()
    F["n_templates"] = tc.groupby(level=keys).size()
    F["top_template_share"] = tc.groupby(level=keys).max() / F.n_lines
    p = tc / tc.groupby(level=keys).transform("sum")
    F["entropy"] = (-(p * np.log(p))).groupby(level=keys).sum()
    F["n_new_templates"] = L2[L2.new == 1].groupby(keys, observed=True).event_id.nunique().reindex(F.index).fillna(0)
    if "y_line" in L:
        F["y"] = g.y_line.max()
    return F.fillna(0).reset_index()


# ------------------------------------------------------------------ detection
def detect(F: pd.DataFrame, ent: str | None, split: pd.Series, use_rule: bool) -> pd.DataFrame:
    feat = [c for c in F.columns if c not in ("wid", "y", ent)]
    X = np.log1p(F[feat].clip(lower=0).astype(float))
    tr = (split == "train").to_numpy()
    iso = IsolationForest(n_estimators=150, random_state=42, n_jobs=-1).fit(X[tr][:200_000])
    raw = -iso.score_samples(X)
    ref = np.sort(raw[tr])
    s_if = np.searchsorted(ref, raw) / max(len(ref), 1)
    s_if = np.clip((s_if - 0.9) / 0.1, 0, 1)                    # 0 below the train 90th pct, 1 at the train max
    # causal robust z per entity on the "bad" metrics
    key = [c for c in feat if c in ("error_rate", "n_error", "n_fatal", "n_failure", "n_new_templates", "n_lines")
           or c.startswith("cat_") or (c.startswith("num_") and c.endswith("_max"))] or feat[:4]
    grp = F[ent] if ent else pd.Series(0, index=F.index)
    zs = []
    for c in key:
        x = F[c].astype(float)
        r = x.groupby(grp).transform(lambda s: s.shift(1).rolling(48, min_periods=6).median())
        mad = (x - r).abs().groupby(grp).transform(lambda s: s.shift(1).rolling(48, min_periods=6).median())
        zs.append(((x - r) / (1.4826 * mad + np.maximum(1.0, 0.1 * r.abs()))).fillna(0).to_numpy())
    z = np.max(np.vstack(zs), axis=0) if zs else np.zeros(len(F))
    s_stat = np.clip((z - 2) / 6, 0, 1)
    s_nov = np.clip(F["n_new_templates"].to_numpy() / 2, 0, 1)
    sig = [s_stat, s_if, s_nov]
    if use_rule and "n_failure" in F:
        s_rule = np.clip(F["n_failure"].to_numpy() / 2, 0, 1)    # the plan's knowledge: a template that reports a failure
        sig.append(s_rule)
    S = np.vstack(sig)
    fused = S.mean(0) + 0.5 * S.max(0) * (S.max(0) >= 1)        # one certain signal is not drowned by quiet ones
    fused = np.clip(fused / 1.5, 0, 1)
    out = F[["wid"] + ([ent] if ent else []) + (["y"] if "y" in F else [])].copy()
    out["score"], out["n_signals"] = fused, (S > 0.5).sum(0)
    for n, s in zip(["stat", "iforest", "novelty", "rule"], sig):
        out[f"s_{n}"] = s
    return out


def adaptive_alarm(D: pd.DataFrame, split: pd.Series) -> tuple[np.ndarray, float]:
    """Alarm = score >= max(trailing q0.95 of earlier scores, floor) and >= 2 signals agree. Floor chosen on val (best F1 when
    labels exist, else the train 99th percentile)."""
    s = pd.Series(D.score.to_numpy())
    trail = s.shift(1).rolling(2016, min_periods=50).quantile(0.95).fillna(1.0).to_numpy()
    agree = (D.n_signals.to_numpy() >= 2) | (D.get("s_rule", pd.Series(0, index=D.index)).to_numpy() >= 1)
    va = (split == "val").to_numpy()
    floor = float(np.quantile(D.score[(split == "train").to_numpy()], 0.99))
    if "y" in D and D.y[va].sum():
        best = -1
        for f in np.linspace(0.2, 0.9, 15):
            a = (D.score.to_numpy() >= np.maximum(trail, f)) & agree
            tp, fp, fn = (a & (D.y == 1))[va].sum(), (a & (D.y == 0))[va].sum(), (~a & (D.y == 1))[va].sum()
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best:
                best, floor = f1, float(f)
    return (D.score.to_numpy() >= np.maximum(trail, floor)) & agree, floor


def onsets(y: np.ndarray, gap: int) -> np.ndarray:
    idx = np.nonzero(y)[0]
    if not len(idx):
        return idx
    return idx[np.r_[True, np.diff(idx) > gap]]


def eval_detection(D: pd.DataFrame, alarm: np.ndarray, split: pd.Series, W: int, dense_index: np.ndarray | None) -> dict:
    res = {}
    for s in ["val", "test"]:
        m = (split == s).to_numpy()
        if "y" not in D or len(set(D.y[m])) < 2:
            continue
        y, sc, a = D.y.to_numpy()[m], D.score.to_numpy()[m], alarm[m]
        r = {"windows": int(m.sum()), "positive_share": round(float(y.mean()), 4), "roc_auc": round(float(roc_auc_score(y, sc)), 3),
             "pr_auc": round(float(average_precision_score(y, sc)), 3),
             "alarm_precision": round(float(y[a].mean()), 3) if a.sum() else None, "alarm_recall": round(float(a[y == 1].mean()), 3)}
        for n in ["stat", "iforest", "novelty", "rule"]:
            if f"s_{n}" in D:
                r[f"roc_{n}"] = round(float(roc_auc_score(y, D[f"s_{n}"].to_numpy()[m])), 3)
        # onset-level early warning on the dense global timeline
        if dense_index is not None:
            gap = max(6, 1800 // W)
            L_ = max(6, 3600 // W)
            wid = D.wid.to_numpy()[m]
            full = np.arange(wid.min(), wid.max() + 1)
            yy = np.zeros(len(full), bool)
            yy[wid[y == 1] - wid.min()] = True
            aa = np.zeros(len(full), bool)
            aa[wid[a] - wid.min()] = True
            on = onsets(yy, gap)
            early = sum(aa[max(0, o - L_):o].any() for o in on)
            det = sum(aa[o:o + 3].any() for o in on)
            ai = np.nonzero(aa)[0]
            eps = ai[np.r_[True, np.diff(ai) > 2]] if len(ai) else ai
            false = sum(not yy[e:e + L_ + 1].any() for e in eps)
            days = len(full) * W / 86400
            r.update(onsets=int(len(on)), warned_before=int(early), detected_within_3_windows=int(det),
                     alarm_episodes=int(len(eps)), false_alarms_per_day=round(false / max(days, 1e-9), 2))
        res[s] = r
    return res


# ------------------------------------------------------------------ prediction (global, needs time-stamped labels)
def roll(F: pd.DataFrame, L: int) -> pd.DataFrame:
    base = [c for c in F.columns if c not in ("wid", "y")]
    out = {}
    for c in base:
        x = F[c].astype(float)
        out[f"{c}__last"] = x
        out[f"{c}__mean"] = x.rolling(L, min_periods=1).mean()
        out[f"{c}__max"] = x.rolling(L, min_periods=1).max()
        out[f"{c}__slope"] = x.diff(L // 2).fillna(0)
    return pd.DataFrame(out)


def predict(G: pd.DataFrame, split: pd.Series, W: int) -> dict:
    """G: dense global feature grid (empty windows = 0). Target: an onset within the next 30 min (>= 3 windows)."""
    import lightgbm as lgb
    if "y" not in G or G.y.sum() < 10:
        return {"skipped": "no time-stamped labels"}
    H, L, gap = max(3, 1800 // W), max(6, 3600 // W), max(6, 1800 // W)
    y = G.y.to_numpy().astype(bool)
    on = np.zeros(len(G), bool)
    on[onsets(y, gap)] = True
    fut = pd.Series(on[::-1].astype(int)).rolling(H, min_periods=1).max().to_numpy()[::-1]
    target = np.r_[fut[1:], 0].astype(int)                       # onset in (t, t+H]
    X = roll(G.drop(columns=["y"]), L)
    X["hour"] = (G.wid * W // 3600 % 24).to_numpy()
    keep = ~y                                                     # rows inside an ongoing burst are not "before" anything
    res = {"horizon_windows": int(H), "lookback_windows": int(L)}
    tr, va, te = [((split == s).to_numpy() & keep) for s in ("train", "val", "test")]
    if target[tr].sum() < 5 or target[va].sum() < 2:
        return {"skipped": f"too few onsets (train {int(target[tr].sum())}, val {int(target[va].sum())})"}
    pos = max(target[tr].mean(), 1e-4)
    m1 = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.7, reg_lambda=5, scale_pos_weight=min(50, (1 - pos) / pos), verbose=-1, random_state=42)
    m1.fit(X[tr], target[tr], eval_set=[(X[va], target[va])], eval_metric="average_precision",
           callbacks=[lgb.early_stopping(40, verbose=False)])
    m2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000)).fit(X[tr].fillna(0), target[tr])
    cand = {"lgbm": m1.predict_proba(X)[:, 1], "logreg": m2.predict_proba(X.fillna(0))[:, 1]}
    vpr = {k: float(average_precision_score(target[va], v[va])) for k, v in cand.items()}
    best = max(vpr, key=vpr.get)
    p = cand[best]
    res["val_pr_auc"] = {k: round(v, 4) for k, v in vpr.items()}
    res["chosen"] = best
    for s, m in [("val", va), ("test", te)]:
        if len(set(target[m])) == 2:
            b = float(target[m].mean())
            pr = float(average_precision_score(target[m], p[m]))
            res[s] = {"rows": int(m.sum()), "base_rate": round(b, 4), "pr_auc": round(pr, 4), "lift": round(pr / b, 2),
                      "roc_auc": round(float(roc_auc_score(target[m], p[m])), 3), "onsets": int(on[m].sum())}
    if best == "lgbm":
        imp = pd.Series(m1.booster_.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
        res["top_features"] = [f"{k}" for k in imp.index[:10]]
    return res


# ------------------------------------------------------------------ session / lifecycle features (context-aware)
SESSION_KINDS = ("instance", "request", "session", "job", "block", "transaction", "task", "vm", "container")


def session_fields(plan: dict, use: dict) -> list[str]:
    """Entities the plan identified as session-like (one id per unit of work), plus the entity-label field."""
    f = [e["field"] for e in plan.get("entities", []) if str(e.get("kind", "")).lower() in SESSION_KINDS]
    if use.get("entity_label_field"):
        f.append(use["entity_label_field"])
    return list(dict.fromkeys(f))


def session_features(L: pd.DataFrame, ent: str) -> pd.DataFrame:
    """One row per session id: lifespan, line count, bag of templates, numeric metrics, and the timing of every step
    (consecutive template pair) as a robust z against the same step in all other sessions. A slow spawn, a stuck request or a
    retried block shows up as one step taking far longer than usual, which window counts cannot see."""
    S = L.loc[L[ent].notna(), [ent, "epoch", "event_id"] + [c for c in L.columns if c.startswith("num_")]].sort_values([ent, "epoch"])
    if S.empty:
        return pd.DataFrame()
    S["nxt"] = S.groupby(ent).event_id.shift(-1)
    S["dt"] = S.groupby(ent).epoch.shift(-1) - S.epoch
    tr = S.dropna(subset=["nxt"]).copy()
    tr["step"] = tr.event_id.astype(str) + ">" + tr.nxt.astype(int).astype(str)
    st = tr.groupby("step").dt.agg(["median", lambda x: (x - x.median()).abs().median(), "size"])
    st.columns = ["med", "mad", "n"]
    st = st[st.n >= 5]                                           # a step seen in < 5 sessions has no reliable "usual" time
    tr = tr.join(st, on="step", how="inner")
    tr["z"] = (tr.dt - tr.med) / (1.4826 * tr.mad + 0.05 * tr.med.abs() + 0.5)
    g = S.groupby(ent)
    F = pd.DataFrame({"n_lines": g.size(), "lifespan_s": g.epoch.max() - g.epoch.min(), "n_templates": g.event_id.nunique()})
    if len(tr):
        F["step_z_max"] = tr.groupby(ent).z.max()
        F["step_slowest_s"] = tr.groupby(ent).dt.max()
        F["n_slow_steps"] = tr[tr.z > 3].groupby(ent).size()
    for c in [c for c in S.columns if c.startswith("num_")]:
        F[f"{c}_max"] = g[c].max()
    bag = S.groupby([ent, "event_id"]).size().unstack(fill_value=0)
    bag = bag.loc[:, bag.gt(0).mean() > 0.02]                    # templates seen in > 2% of sessions
    bag.columns = [f"tpl_{c}" for c in bag.columns]
    return F.join(bag).fillna(0)


def session_detect(F: pd.DataFrame) -> pd.DataFrame:
    """Unsupervised: timing outliers (robust z of the slowest step), Isolation Forest on the whole session profile, and a
    rare-path signal (a session using templates few others use)."""
    X = np.log1p(F.clip(lower=0).astype(float))
    raw = -IsolationForest(n_estimators=200, random_state=42).fit(X).score_samples(X)
    s_if = (pd.Series(raw).rank(pct=True).to_numpy() - 0.9).clip(0) / 0.1
    s_time = np.clip((F.get("step_z_max", pd.Series(0, index=F.index)).to_numpy() - 3) / 7, 0, 1)
    tp = [c for c in F.columns if c.startswith("tpl_")]
    if tp:
        share = (F[tp] > 0).mean()
        rare = ((F[tp] > 0) * (1 - share)).max(axis=1).to_numpy()
        s_rare = np.clip((rare - 0.9) / 0.1, 0, 1)
    else:
        s_rare = np.zeros(len(F))
    S = np.vstack([s_time, s_if, s_rare])
    out = pd.DataFrame({"score": np.clip(S.mean(0) + 0.5 * S.max(0), 0, 1.5) / 1.5, "s_timing": s_time, "s_iforest": s_if, "s_rare_path": s_rare},
                       index=F.index)
    out["alarm"] = (out.score >= max(0.5, float(out.score.quantile(0.98)))) & ((S > 0.5).sum(0) >= 1)
    return out


# ------------------------------------------------------------------ entity-label evaluation (e.g. OpenStack instance ids)
def eval_entities(D: pd.DataFrame, field: str, ids: set[str], alarm: np.ndarray) -> dict:
    g = D.assign(alarm=alarm).groupby(field).agg(score=("score", "max"), alarms=("alarm", "sum"))
    y = g.index.isin(ids).astype(int)
    if len(set(y)) < 2:
        return {"skipped": "label ids not found among entities"}
    k = int(y.sum())
    top = np.argsort(-g.score.to_numpy())[:k]
    flagged = g.alarms.to_numpy() > 0
    return {"entities": int(len(g)), "labelled_anomalous": k, "roc_auc": round(float(roc_auc_score(y, g.score)), 3),
            "precision_at_k": round(float(y[top].mean()), 3), "flagged": int(flagged.sum()),
            "flagged_precision": round(float(y[flagged].mean()), 3) if flagged.any() else None,
            "flagged_recall": round(float(flagged[y == 1].mean()), 3)}


# ------------------------------------------------------------------ run
def run(name: str, entity_labels: str | None = None, use_llm: bool = True, variants=("baseline", "heuristic", "llm")) -> dict:
    t0 = time.time()
    df, tpl, spec = load(name)
    _, out = _dir(name)
    out.mkdir(parents=True, exist_ok=True)
    ids = None
    if entity_labels:
        txt = Path(entity_labels).read_text(encoding="utf-8")
        ids = set(re.findall(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", txt)) or \
            {l.strip() for l in txt.splitlines() if l.strip() and " " not in l.strip()}
    prof = profile(df, tpl, spec)
    plans = {}
    if "llm" in variants and use_llm:
        plans["llm"] = build_plan(df, tpl, spec, out, use_llm=True)
    hp, rej = verify_plan(heuristic_plan(df, tpl, prof), df, tpl)
    hp.update(categories={str(k): v for k, v in heuristic_categories(tpl).items()}, source="heuristic", rejected=rej)
    plans["heuristic"] = hp
    plans["baseline"] = {**hp, "entities": [], "numeric": []}
    # the evaluation label must be the SAME for every variant; the LLM's, else the verified heuristic one (a field empty on most
    # lines and holding codes on a few: BGL's alert column, which the LLM read as an entity)
    label_plan = (plans.get("llm") or {}).get("label") or hp.get("label")
    report_label_source = "llm" if (plans.get("llm") or {}).get("label") else ("heuristic" if hp.get("label") else None)
    for p in plans.values():
        p["label"] = label_plan
    hint = (plans.get("llm") or {}).get("window_hint_s")
    epoch = epoch_s(df.ts).astype(np.int64)
    W, tried = choose_window(epoch, hint)
    # chronological split over non-empty global windows
    wids = np.unique(epoch // W)
    c1, c2 = wids[int(len(wids) * 0.60)], wids[int(len(wids) * 0.75)]
    sp = lambda w: pd.Series(np.where(w < c1, "train", np.where(w < c2, "val", "test")))  # noqa: E731
    report = {"dataset": name, "lines": len(df), "templates": len(tpl), "window_s": W, "window_choice": tried, "window_hint_s": hint,
              "label": label_plan, "label_from": report_label_source,
              "split_note": "chronological 60/15/25 over non-empty windows; all thresholds and model choices on val",
              "plan": {k: {kk: p.get(kk) for kk in ("source", "system", "label", "severity", "entities", "numeric", "rejected",
                                                    "n_templates_llm", "llm")} for k, p in plans.items()},
              "variants": {}}
    for v in variants:
        if v not in plans:
            continue
        L, use = annotate(df, tpl, plans[v], v, ids)
        R = {"uses": use}
        G = features(L, W, None)
        full = pd.DataFrame({"wid": np.arange(G.wid.min(), G.wid.max() + 1)})
        Gd = full.merge(G, on="wid", how="left").fillna(0)
        gs = sp(G.wid.to_numpy())
        D = detect(G, None, gs, use_rule=(v != "baseline"))
        alarm, floor = adaptive_alarm(D, gs)
        R["features"] = [c for c in G.columns if c not in ("wid", "y")]
        R["detection_global"] = {"floor": round(floor, 3), **eval_detection(D, alarm, gs, W, Gd.wid.to_numpy())}
        R["prediction_global"] = predict(Gd, sp(Gd.wid.to_numpy()), W)
        for ent in use["entities"]:
            Fe = features(L, W, ent)
            es = sp(Fe.wid.to_numpy())
            De = detect(Fe, ent, es, use_rule=(v != "baseline"))
            ae, fl = adaptive_alarm(De, es)
            key = f"detection_{ent}"
            R[key] = {"floor": round(fl, 3), **eval_detection(De, ae, es, W, None)}
            if ids and ent == use.get("entity_label_field"):
                R["entity_label_eval"] = {"field": ent, **eval_entities(De, ent, ids, ae)}
            if v == variants[-1]:
                De.assign(alarm=ae).to_parquet(out / f"scores_{slug(ent)}.parquet", index=False)
        if v != "baseline":                                          # lifecycle features need to know which field is a session
            for sf in session_fields(plans[v], {}):                  # only sessions THIS plan found; labels only score them
                if sf not in L:
                    L[sf] = df[sf].astype("string")
                SF = session_features(L, sf)
                if len(SF) < 20:
                    continue
                SD = session_detect(SF)
                r = {"sessions": int(len(SF)), "features": int(SF.shape[1]), "flagged": int(SD.alarm.sum())}
                if ids and sf == use.get("entity_label_field"):
                    y = SD.index.isin(ids).astype(int)
                    k = int(y.sum())
                    if 0 < k < len(y):
                        top = np.argsort(-SD.score.to_numpy())[:k]
                        r.update(labelled_anomalous=k, roc_auc=round(float(roc_auc_score(y, SD.score)), 3),
                                 precision_at_k=round(float(y[top].mean()), 3), flagged_precision=round(float(y[SD.alarm.to_numpy()].mean()), 3)
                                 if SD.alarm.any() else None, flagged_recall=round(float(SD.alarm.to_numpy()[y == 1].mean()), 3),
                                 roc_by_signal={c: round(float(roc_auc_score(y, SD[c])), 3) for c in ["s_timing", "s_iforest", "s_rare_path"]})
                R[f"sessions_{sf}"] = r
                if v == variants[-1]:
                    SD.join(SF[[c for c in SF.columns if not c.startswith("tpl_")]]).reset_index().to_parquet(out / f"sessions_{slug(sf)}.parquet", index=False)
        if v == variants[-1]:
            D.assign(alarm=alarm).to_parquet(out / "scores_global.parquet", index=False)
            G.to_parquet(out / "features_global.parquet", index=False)
        report["variants"][v] = R
        print(f"[{name}] {v}: done ({time.time() - t0:.0f}s)")
    report["seconds"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (out / "report.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(r: dict) -> str:
    L = [f"# Generic pipeline: {r['dataset']}", "", f"{r['lines']:,} lines · {r['templates']} templates · window {r['window_s']} s "
         f"(hint {r['window_hint_s']}) · {r['split_note']}.", ""]
    p = r["plan"].get("llm") or r["plan"]["heuristic"]
    L += [f"**System (plan):** {p.get('system')}", f"**Label:** {p.get('label')}", f"**Entities:** {[e['field'] + str([h['name'] for h in e['hierarchy']]) for e in p.get('entities') or []]}",
          f"**Numeric metrics extracted:** {[n['name'] + ' (' + n['meaning'] + ')' for n in p.get('numeric') or []]}",
          f"**Rejected proposals:** {p.get('rejected')}", ""]
    rows = []
    for v, R in r["variants"].items():
        for scope in [k for k in R if k.startswith("detection_")]:
            for s in ("val", "test"):
                e = R[scope].get(s)
                if e:
                    rows.append(f"| {v} | {scope.removeprefix('detection_')} | {s} | {e['roc_auc']} | {e['pr_auc']} | {e['positive_share']} | "
                                f"{e.get('alarm_precision')} | {e.get('alarm_recall')} | {e.get('warned_before', '-')}/{e.get('onsets', '-')} | "
                                f"{e.get('false_alarms_per_day', '-')} |")
    if rows:
        L += ["## Detection (window flagged vs window contains labelled anomalies)", "",
              "| variant | scope | split | ROC-AUC | PR-AUC | positive share | alarm precision | alarm recall | onsets warned before | false alarms/day |",
              "|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    rows = []
    for v, R in r["variants"].items():
        P = R.get("prediction_global", {})
        for s in ("val", "test"):
            if s in P:
                rows.append(f"| {v} | {s} | {P['chosen']} | {P[s]['pr_auc']} | {P[s]['base_rate']} | {P[s]['lift']} | {P[s]['roc_auc']} |")
        if "skipped" in P:
            rows.append(f"| {v} | - | skipped: {P['skipped']} | | | | |")
    L += ["## Prediction (onset in the next 30 min, global)", "", "| variant | split | model | PR-AUC | base rate | lift | ROC-AUC |",
          "|---|---|---|---|---|---|---|"] + rows + [""]
    rows = []
    for v, R in r["variants"].items():
        if "entity_label_eval" in R:
            e = R["entity_label_eval"]
            rows.append(f"| {v} | window counts per {e['field']} | {e.get('entities')} | {e.get('roc_auc')} | {e.get('precision_at_k')} | "
                        f"{e.get('flagged')} | {e.get('flagged_recall')} |")
        for k, e in R.items():
            if k.startswith("sessions_") and "roc_auc" in e:
                rows.append(f"| {v} | session lifecycle ({k.removeprefix('sessions_')}) | {e['sessions']} | {e['roc_auc']} | {e['precision_at_k']} | "
                            f"{e['flagged']} | {e['flagged_recall']} |")
    if rows:
        L += ["## Entity-level detection (labelled anomalous ids)", "", "| variant | method | entities | ROC-AUC | precision@k | flagged | recall of flags |",
              "|---|---|---|---|---|---|---|"] + rows + [""]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--entity-labels")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    r = run(a.name, a.entity_labels, not a.no_llm, ("baseline", "heuristic") if a.no_llm else ("baseline", "heuristic", "llm"))
    print((ROOT / "data" / "generic" / a.name / "report.md").read_text(encoding="utf-8"))
