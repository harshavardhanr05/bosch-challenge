"""Day 2 step 2: predict incidents and failures (FR-D2-07..14, FR-D2-32). Prediction Agent core. No LLM, by design.

Task: for every active 5-minute window (scope global) and every (rack, window) where the rack logged in the last hour
(scope rack), the probability that an alert onset of that scope starts within the next 30 minutes.

Candidates, all chosen on VALIDATION only:
  lgbm         LightGBM, scale_pos_weight, early stopping on validation average precision
  logreg       balanced logistic regression (SRS comparator; may win with few positives)
  persistence  Day 1 rule: alarms in the last hour (comparator)
  specialists  (global) multi-agent: one LightGBM per failure family, combined by noisy-OR
  + verifier   (multi-agent) a High/Medium tier stands only when the Log Analysis or Correlation agent corroborates it
Then: Platt / isotonic calibration on validation, High / Medium tiers frozen on validation, SHAP reasons in words,
risk pattern (FR-D2-32), ETA with interval (Poisson trend), and one evaluation on test_dev and on the fresh holdout.
Also: leakage demonstration and a horizon sweep (validation). Writes predictions.parquet, eval_day2.json, reports/leakage.json.
"""
from __future__ import annotations

import json
import re
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from logpulse.day2.common import apply_alarm_rule, cfg1, d2cfg, day2_splits, dump_json, onsets, out_dir, rep_dir

warnings.filterwarnings("ignore")
BASE = ["n_lines", "n_error", "error_rate", "n_warning", "n_distinct_nodes", "n_distinct_templates", "n_new_templates",
        "template_entropy", "top_template_share", "n_corrected", "n_retry_timeout", "n_restart"]
VS_BASE = ["n_corrected", "error_rate", "n_lines", "n_new_templates", "n_retry_timeout"]
NICE = {"n_lines": "log volume", "n_error": "error lines", "error_rate": "error rate", "n_warning": "warning lines",
        "n_distinct_nodes": "distinct nodes logging (resource spread proxy)", "n_distinct_templates": "distinct message types",
        "n_new_templates": "never-seen message types", "template_entropy": "message mix entropy", "top_template_share": "share of the top message",
        "n_corrected": "corrected memory/cache errors (memory proxy)", "n_retry_timeout": "timeouts/retries (latency proxy)",
        "n_restart": "restart / start-up messages", "n_anom": "Day 1 alarms", "max_fused": "Day 1 anomaly score",
        "inc_size": "size of the open incident", "inc_racks": "racks in the open incident", "inc_age_min": "age of the open incident (min)",
        "g_n_error": "system-wide error lines", "g_n_anom": "system-wide alarms", "gap_before_min": "minutes of log gap before this window"}
AGG = {"last": "now", "mean": "1-h average", "max": "1-h max", "slope": "1-h trend", "ewma": "recent trend (EWMA)", "vs_baseline": "vs its usual level"}


# ------------------------------------------------------------------ rolling features on dense (T x R) frames, vectorised
def roll_feats(dense: dict[str, pd.DataFrame], L: int) -> dict[str, pd.DataFrame]:
    out = {}
    k = np.arange(L, dtype=float) - (L - 1) / 2
    denom = float(k @ k)
    for name, D in dense.items():
        r = D.rolling(L, min_periods=L // 2)
        out[f"{name}__last"] = D
        out[f"{name}__mean"] = r.mean()
        out[f"{name}__max"] = r.max()
        idx = pd.DataFrame(np.arange(len(D))[:, None].repeat(D.shape[1], 1), index=D.index, columns=D.columns, dtype=float)
        sx, skx = D.rolling(L, min_periods=L).sum(), (D * idx).rolling(L, min_periods=L).sum()
        kbar = idx - (L - 1) / 2
        out[f"{name}__slope"] = (skx - kbar * sx) / denom
        out[f"{name}__ewma"] = D.ewm(span=6).mean()
    return out


def stack(feats: dict[str, pd.DataFrame], mask: np.ndarray | None = None) -> pd.DataFrame:
    """Dense (T x R) frames -> long rows (window, entity), keeping only `mask` cells; float32 to stay well under 6 GB."""
    first = next(iter(feats.values()))
    T, R = first.index.to_numpy(), np.asarray(first.columns)
    mask = np.ones((len(T), len(R)), bool) if mask is None else mask
    ii, jj = np.nonzero(mask)
    idx = pd.MultiIndex.from_arrays([T[ii], R[jj]], names=["window_id", "entity_id"])
    return pd.DataFrame({n: F.to_numpy(dtype=np.float32, na_value=np.nan)[ii, jj] for n, F in feats.items()}, index=idx)


# ------------------------------------------------------------------ frame building (global or rack)
def build_frame(scope: str, n_tpl: int | None = None, include_leaky: bool = False, horizon_min: int | None = None):
    c1, c2 = cfg1(), d2cfg()["predict"]
    out, W = out_dir(), c1["windows"]["primary_s"]
    L, H = c2["lookback_windows"], (horizon_min or c2["horizon_minutes"]) * 60
    n_tpl = n_tpl or c2["n_templates"]
    tl = day2_splits()
    act = tl.loc[tl.split2 != "gap", ["window_id", "split2"]].sort_values("window_id")
    T = pd.Index(act.window_id.to_numpy(), name="window_id")
    f = pd.read_parquet(out / "window_features_5m.parquet")
    ents = ["all"] if scope == "global" else sorted(f.loc[f.entity_type == "rack", "entity_id"].unique())
    fe = f[f.entity_type == scope]

    def dense(col, frame=fe, fill=0.0):
        D = frame.pivot_table(index="window_id", columns="entity_id", values=col, aggfunc="first").reindex(index=T, columns=ents)
        return D if fill is None else D.fillna(fill)
    base = {m: dense(m, fill=None if m == "error_rate" else 0.0) for m in BASE}
    # precursor templates (train lift, q < 0.05 first), minus leaky ones unless the leakage demo asks for them
    leaky = set(json.loads((out / "leaky_templates.json").read_text()))
    pre = pd.read_parquet(out / "precursors.parquet").sort_values(["q_value", "lift_30m"], ascending=[True, False])
    pre = pre[pre.lift_30m > 1]
    tpls = [int(e) for e in pre.event_id if include_leaky or int(e) not in leaky][:n_tpl]
    if include_leaky:                                       # leakage demo: the fatal templates that ARE the alert
        tpls = sorted(leaky)[:n_tpl]
    tc = (pl.scan_parquet(out / "bgl_structured.parquet").filter(pl.col("event_id").is_in(tpls))
          .group_by((pl.col("epoch") // W).alias("window_id"), pl.col("rack" if scope == "rack" else "event_id").alias("key"), "event_id")
          .len().collect().to_pandas())
    for e in tpls:
        s = tc[tc.event_id == e]
        if scope == "global":
            D = s.groupby("window_id")["len"].sum().reindex(T).fillna(0).to_frame("all")
        else:
            D = s.pivot_table(index="window_id", columns="key", values="len", aggfunc="sum").reindex(index=T, columns=ents).fillna(0)
        base[f"tpl{e}"] = np.log1p(D)
    # Day 1 alarms (default rule) and anomaly scores
    an = apply_alarm_rule(pd.read_parquet(out / "anomalies.parquet", columns=["anomaly_id", "window_id", "entity_type", "entity_id", "score_fused",
                                                                                  "cap_reason", "severity"]))
    al = an[an.severity.isin(["medium", "high"])]
    passed = an[an.cap_reason == "passed"]
    if scope == "global":
        base["n_anom"] = al.groupby("window_id").size().reindex(T).fillna(0).to_frame("all")
        base["max_fused"] = passed.groupby("window_id").score_fused.max().reindex(T).fillna(0).to_frame("all")
    else:
        ar = al[al.entity_type == "rack"]
        base["n_anom"] = ar.pivot_table(index="window_id", columns="entity_id", values="anomaly_id", aggfunc="size").reindex(index=T, columns=ents).fillna(0)
        pr = passed[passed.entity_type == "rack"]
        base["max_fused"] = pr.pivot_table(index="window_id", columns="entity_id", values="score_fused", aggfunc="max").reindex(index=T, columns=ents).fillna(0)
    # multi-agent input: Correlation Agent context, causal (only anomalies at or before the window)
    inc = _incident_feats(scope, T, ents)
    base.update(inc)
    feats = roll_feats(base, L)
    # baselines: value vs usual level (from Day 1 baselines; trailing, no look-ahead)
    bl = pd.read_parquet(out / "baselines_5m.parquet", columns=["window_id", "entity_type", "entity_id", "metric", "median"])
    bl = bl[bl.entity_type == scope]
    for m in VS_BASE:
        B = bl[bl.metric == m].pivot_table(index="window_id", columns="entity_id", values="median").reindex(index=T, columns=ents)
        B = B.fillna(B.median())
        feats[f"{m}__vs_baseline"] = (base[m] + (0.01 if m == "error_rate" else 0)) / (B + (0.01 if m == "error_rate" else 1e-3))
    if scope == "rack":                                    # system-wide context for every rack row
        g = f[f.entity_type == "global"].set_index("window_id").reindex(T)
        ga = al.groupby("window_id").size().reindex(T).fillna(0)
        for name, ser in (("g_n_error", g.n_error.fillna(0)), ("g_n_anom", ga)):
            feats[f"{name}__last"] = pd.DataFrame(np.repeat(ser.to_numpy()[:, None], len(ents), 1), index=T, columns=ents)
            feats[f"{name}__max"] = feats[f"{name}__last"].rolling(L, min_periods=1).max()
    gap = pd.Series(np.r_[0, np.diff(T.to_numpy()) - 1] * W / 60, index=T)
    feats["gap_before_min"] = pd.DataFrame(np.repeat(gap.to_numpy()[:, None], len(ents), 1), index=T, columns=ents)
    hod = pd.Series((T.to_numpy() * W // 3600) % 24, index=T)
    feats["hour_of_day"] = pd.DataFrame(np.repeat(hod.to_numpy()[:, None], len(ents), 1), index=T, columns=ents)
    # rows: global = every active window; rack = the rack logged at least once in the last hour
    mask = None if scope == "global" else (base["n_lines"].rolling(L, min_periods=1).sum().to_numpy() > 0)
    X = stack(feats, mask)
    del feats
    # labels: onset of THIS scope (rack onsets per rack) within H after the window ends; drop windows inside a burst
    on = onsets(scope)
    y = np.zeros(len(X), dtype=int)
    keep = np.ones(len(X), dtype=bool)
    fam = {k: np.zeros(len(X), dtype=int) for k in c2["families"]}
    wv = X.index.get_level_values("window_id").to_numpy()
    ev = X.index.get_level_values("entity_id").to_numpy()
    groups = {"all": np.arange(len(X))} if scope == "global" else pd.Series(np.arange(len(X))).groupby(ev).indices
    for e, ix in groups.items():
        o = on if scope == "global" else on[on.entity_id == e]
        oe = o.onset_epoch.to_numpy(); be = oe + o.duration_s.fillna(0).to_numpy().astype(np.int64)
        w0 = wv[ix] * W
        k = np.searchsorted(oe, w0 + W, side="left") - 1
        keep[ix] = ~((k >= 0) & (np.where(k >= 0, be[np.maximum(k, 0)], -1) >= w0))
        p = np.searchsorted(oe, w0 + W, side="left")
        if len(oe):
            hit = (p < len(oe)) & (oe[np.minimum(p, len(oe) - 1)] < w0 + W + H)
            y[ix] = hit
            if scope == "global":
                cats = o.alert_categories.to_numpy()
                for fname, rx in c2["families"].items():
                    rr = re.compile(rx)
                    famhit = np.array([any(rr.match(c) for c in cs) for cs in cats])
                    # family label: the NEXT onset within H belongs to this family
                    fam[fname][ix] = hit & famhit[np.minimum(p, len(oe) - 1)]
    meta = pd.DataFrame({"window_id": wv, "entity_id": ev, "y": y}, index=X.index)
    for fname, v in fam.items():
        meta[f"y_{fname}"] = v
    meta["split2"] = pd.Series(wv).map(dict(zip(act.window_id, act.split2))).to_numpy()
    X, meta = X[keep], meta[keep]
    assert not any(("label" in c or "is_alert" in c or c == "y") for c in X.columns)   # leakage guard (FR-D2-08)
    return X.astype("float32"), meta, {"templates": tpls, "n_features": X.shape[1]}


def _incident_feats(scope: str, T: pd.Index, ents: list[str]) -> dict[str, pd.DataFrame]:
    """Correlation Agent context as features, causal: for window w, the incident(s) with an alarm in [w-2, w]:
    anomalies so far, racks so far, minutes since the incident started."""
    out = out_dir()
    p = out / "anomaly_incident.parquet"
    z = {n: pd.DataFrame(0.0, index=T, columns=ents) for n in ("inc_size", "inc_racks", "inc_age_min")}
    if not p.exists():
        return z
    W = cfg1()["windows"]["primary_s"]
    an = pd.read_parquet(out / "anomalies.parquet", columns=["anomaly_id", "window_id", "entity_type", "entity_id"]).merge(pd.read_parquet(p), on="anomaly_id")
    inc = pd.read_parquet(out / "incidents.parquet", columns=["incident_id", "racks"])
    racks = dict(zip(inc.incident_id, inc.racks))
    pos = {w: i for i, w in enumerate(T)}
    for iid, g in an.sort_values("window_id").groupby("incident_id"):
        ws = g.window_id.to_numpy(); start = ws.min()
        cols = ["all"] if scope == "global" else [r for r in racks.get(iid, []) if r in z["inc_size"].columns]
        if not cols:
            continue
        seen = 0
        for w in sorted(set(ws)):
            seen += int((ws == w).sum())
            for dw in (0, 1, 2):                                      # open for 2 windows after each alarm
                if w + dw in pos:
                    i = pos[w + dw]
                    for c in cols:
                        z["inc_size"].iat[i, z["inc_size"].columns.get_loc(c)] = max(z["inc_size"].iat[i, z["inc_size"].columns.get_loc(c)], seen)
                        z["inc_racks"].iat[i, z["inc_racks"].columns.get_loc(c)] = max(z["inc_racks"].iat[i, z["inc_racks"].columns.get_loc(c)], len(racks.get(iid, [])))
                        z["inc_age_min"].iat[i, z["inc_age_min"].columns.get_loc(c)] = (w + dw - start) * W / 60
    return z


# ------------------------------------------------------------------ models
def fit_lgbm(Xtr, ytr, Xva, yva, seed: int):
    pos, neg = int(ytr.sum()), int((1 - ytr).sum())
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=5.0, scale_pos_weight=neg / max(pos, 1), seed=seed, verbose=-1, metric="average_precision")
    return lgb.train(params, lgb.Dataset(Xtr, ytr), 600, valid_sets=[lgb.Dataset(Xva, yva)], callbacks=[lgb.early_stopping(40, verbose=False)])


def fit_logreg(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.05)).fit(Xtr, ytr)


def calibrator(p_va, y_va):
    """Platt on the logit when validation positives < 100 (isotonic collapses tiers with few positives), isotonic otherwise."""
    p_va = np.clip(p_va, 1e-6, 1 - 1e-6)
    if int(y_va.sum()) >= 100:
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_va, y_va)
        if len(np.unique(iso.predict(p_va))) >= 30:          # a few big steps cannot rank rows inside an alarm budget
            return (lambda p: iso.predict(np.clip(p, 1e-6, 1 - 1e-6))), "isotonic"
    lg = LogisticRegression().fit(np.log(p_va / (1 - p_va)).reshape(-1, 1), y_va)
    return (lambda p: lg.predict_proba(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1))[:, 1]), "platt"


def tiers_for(pc, y, target, max_share: dict | None = None):
    """Tier cut = lowest calibrated prob whose validation precision reaches the target. When the target is out of reach
    (BGL: it usually is) fall back to a lift target (high 4x, medium 2x the base rate). Either way an alarm budget caps the
    share of rows a tier may flag, so a weak scope cannot flood the operator (the rack scope did: 2,700 false alarms/day)."""
    base = float(y.mean()) if len(y) else 0.0
    max_share = max_share or {"high": 0.005, "medium": 0.03}

    def thr(prec):
        for t in np.unique(np.round(pc, 6)):
            m = pc >= t
            if m.sum() >= 3 and y[m].mean() >= prec:
                return float(t)
        return None

    def cap(share):
        return float(np.quantile(pc, 1 - share)) + 1e-9

    t = {}
    for name, tgt, lift in [("high", target, 4.0), ("medium", target / 2, 2.0)]:
        v = thr(tgt)
        how = "precision target"
        if v is None:
            v, how = thr(lift * base), f"{lift:.0f}x base rate"
        if v is None:
            v, how = cap(max_share[name]), "alarm budget"
        if v < cap(max_share[name]):
            v, how = cap(max_share[name]), how + " + alarm budget"
        t[name], t[name + "_rule"] = v, how
    if t["medium"] > t["high"]:
        t["medium"] = t["high"]
    return t


def tier_of(p, t):
    return np.where(p >= t["high"], "high", np.where(p >= t["medium"], "medium", "low"))


# ------------------------------------------------------------------ evaluation helpers
def ew_metrics(scope: str, meta: pd.DataFrame, alarm: np.ndarray, split: str, lookback_min: int = 60) -> dict:
    """Early warning on onsets of the scope: an alarm on the same entity (any entity for global) whose window ENDED within
    lookback before the onset. False alarms: alarm episodes (merged per entity) with no onset of that entity in the next hour."""
    W = cfg1()["windows"]["primary_s"]
    meta = meta.reset_index(drop=True)
    m = meta[(meta.split2 == split)]
    a = m[alarm[(meta.split2 == split).to_numpy()]]
    on = onsets(scope)
    on = on[on.split2 == split]
    tl = day2_splits()
    days = max(((tl.split2 == split).sum()) * W / 86400, 1e-9)
    hits, leads, eps_true, eps_false = 0, [], 0, 0
    for e, g in (a.groupby("entity_id") if scope == "rack" else [("all", a)]):
        q = np.sort(g.window_id.unique())
        oe = (on if scope == "global" else on[on.entity_id == e]).onset_epoch.to_numpy()
        # episodes
        if len(q):
            starts = q[np.r_[True, np.diff(q) > 2]]
            for s in starts:
                st = s * W
                if ((oe > st) & (oe <= st + lookback_min * 60)).any():
                    eps_true += 1
                else:
                    eps_false += 1
    for e, g in (on.groupby("entity_id") if scope == "rack" else [("all", on)]):
        q = np.sort(a[a.entity_id == e].window_id.unique()) if scope == "rack" else np.sort(a.window_id.unique())
        qe = (q + 1) * W
        for t in g.onset_epoch:
            mm = (qe <= t) & (qe > t - lookback_min * 60)
            if mm.any():
                hits += 1
                leads.append((t - q[mm].min() * W) / 60)
    n = len(on)
    return {"n_onsets": int(n), "hits": int(hits), "recall": hits / n if n else None, "lead_median_min": float(np.median(leads)) if leads else None,
            "episodes": eps_true + eps_false, "episode_precision": eps_true / (eps_true + eps_false) if eps_true + eps_false else None,
            "false_alarms_per_day": eps_false / days}


def window_metrics(y, p, tier) -> dict:
    y = np.asarray(y); p = np.asarray(p)
    r = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()) if len(y) else None,
         "pr_auc": float(average_precision_score(y, p)) if y.sum() else None, "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
         "brier": float(brier_score_loss(y, np.clip(p, 0, 1))) if len(y) else None}
    for t in ("high", "medium"):
        m = (tier == "high") if t == "high" else np.isin(tier, ["high", "medium"])
        r[f"{t}_support"] = int(m.sum())
        r[f"{t}_precision"] = float(y[m].mean()) if m.sum() else None
        r[f"{t}_recall"] = float(y[m].sum() / y.sum()) if y.sum() else None
    return r


def bootstrap_prauc(y, p, days, n=200, seed=0):
    rng = np.random.default_rng(seed)
    ud = np.unique(days)
    vals = []
    by = {d: np.where(days == d)[0] for d in ud}
    for _ in range(n):
        idx = np.concatenate([by[d] for d in rng.choice(ud, len(ud))])
        if y[idx].sum():
            vals.append(average_precision_score(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


# ------------------------------------------------------------------ reasons, pattern, ETA
def reason_text(feat: str, val: float, base: float | None, up: bool) -> str:
    m = re.match(r"(.+?)__(last|mean|max|slope|ewma|vs_baseline)$", feat)
    name, agg = (m.group(1), m.group(2)) if m else (feat, "")
    label = NICE.get(name, f"precursor template {name[3:]}" if name.startswith("tpl") else name.replace("_", " "))
    if agg == "vs_baseline":
        s = f"{label} is {val:.1f}x its usual level"
    elif agg == "slope":
        s = f"{label} {'rising' if val > 0 else 'falling'} over the last hour ({val:+.2f} per window)"
    else:
        s = f"{label} ({AGG.get(agg, agg)}) = {val:.2f}" + (f", usually {base:.2f}" if base is not None and np.isfinite(base) else "")
    return s + f"; pushes risk {'up' if up else 'down'}"


def pattern_of(features: list[str]) -> str:
    table = d2cfg()["predict"]["pattern_table"]
    for f in features:
        name = f.split("__")[0]
        for pat, keys in table.items():
            if any(name == k or name.startswith(k) or k in name for k in keys):
                return pat
    return "error spike"


def eta_minutes(y: np.ndarray, threshold: float, W: int = 300, alpha: float = 0.05):
    """Poisson log-link trend of a rising count metric over the lookback, extrapolated to `threshold` (train p99).
    (None, None) when the trend is flat or not significant. Unit-tested on a planted exponential."""
    import statsmodels.api as sm
    y = np.maximum(np.nan_to_num(np.asarray(y, float)), 0)
    if y.sum() < 3:
        return None, None
    t = np.arange(len(y), dtype=float)
    try:
        r = sm.GLM(y, sm.add_constant(t), family=sm.families.Poisson()).fit()
    except Exception:
        return None, None
    b, se, pv = float(r.params[1]), float(r.bse[1]), float(r.pvalues[1])
    if not np.isfinite(b) or b <= 0 or pv >= alpha:
        return None, None
    gap = np.log(max(threshold, 1e-9)) - float(r.params[0] + b * t[-1])
    if gap <= 0:
        return 0.0, (0.0, 0.0)
    f = lambda s_: gap / s_ * W / 60  # noqa: E731
    return float(f(b)), (float(f(b + 1.96 * se)), float(f(max(b - 1.96 * se, 1e-6))))


# ------------------------------------------------------------------ main
def run_scope(scope: str, res: dict) -> pd.DataFrame:
    t0 = time.time()
    c2 = d2cfg()["predict"]
    seed = c2["seed"]
    X, meta, info = build_frame(scope)
    cols = list(X.columns)
    tr, va = (meta.split2 == "train").to_numpy(), (meta.split2 == "val").to_numpy()
    y = meta.y.to_numpy()
    print(f"[{scope}] rows {len(X):,} features {len(cols)} | positives train {y[tr].sum()} val {y[va].sum()} | build {time.time() - t0:.0f}s")
    cand, models = {}, {}
    m_lgb = fit_lgbm(X[tr], y[tr], X[va], y[va], seed)
    models["lgbm"] = m_lgb
    cand["lgbm"] = m_lgb.predict(X[va], num_iteration=m_lgb.best_iteration)
    m_lr = fit_logreg(X[tr], y[tr])
    models["logreg"] = m_lr
    cand["logreg"] = m_lr.predict_proba(X[va])[:, 1]
    cand["persistence"] = X.loc[va, "n_anom__max"].to_numpy() + 0.01 * X.loc[va, "max_fused__max"].to_numpy()
    if scope == "global":                                   # multi-agent specialists: one model per failure family, noisy-OR
        spec = {}
        for fname in c2["families"]:
            yf = meta[f"y_{fname}"].to_numpy()
            if yf[tr].sum() >= 15 and yf[va].sum() >= 3:
                spec[fname] = fit_lgbm(X[tr], yf[tr], X[va], yf[va], seed)
        models["specialists"] = spec
        if spec:
            pv = [m.predict(X[va], num_iteration=m.best_iteration) for m in spec.values()]
            cand["specialists"] = 1 - np.prod([1 - np.clip(p, 0, 1) for p in pv], axis=0)
    val_pr = {k: float(average_precision_score(y[va], v)) for k, v in cand.items()}
    choice = max((k for k in val_pr if k != "persistence"), key=val_pr.get)
    print(f"[{scope}] validation PR-AUC {json.dumps({k: round(v, 4) for k, v in val_pr.items()})} base {y[va].mean():.4f} -> {choice}")

    def score(rows: np.ndarray) -> np.ndarray:
        Xr = X[rows]
        if choice == "lgbm":
            return m_lgb.predict(Xr, num_iteration=m_lgb.best_iteration)
        if choice == "logreg":
            return m_lr.predict_proba(Xr)[:, 1]
        return 1 - np.prod([1 - np.clip(m.predict(Xr, num_iteration=m.best_iteration), 0, 1) for m in models["specialists"].values()], axis=0)
    allrows = np.ones(len(X), bool)
    raw = score(allrows)
    cal, cal_kind = calibrator(raw[va], y[va])
    prob = cal(raw)
    tiers = tiers_for(prob[va], y[va], c2["precision_target_high"], c2.get("tier_max_share", {}).get(scope))
    tier = tier_of(prob, tiers)
    # verifier agent (multi-agent cross-check): keep a medium/high tier only when Day 1 or Correlation corroborate it
    corro = (X["n_anom__max"].to_numpy() > 0) | (X.get("inc_size__max", pd.Series(0, index=X.index)).to_numpy() > 0) | \
            (X[[c for c in cols if c.startswith("tpl") and c.endswith("__max")]].to_numpy().sum(1) > 0 if any(c.startswith("tpl") for c in cols) else False)
    tier_v = np.where((tier != "low") & ~corro, np.where(tier == "high", "medium", "low"), tier)
    ew_plain = ew_metrics(scope, meta, tier != "low", "val")
    ew_ver = ew_metrics(scope, meta, tier_v != "low", "val")
    use_verifier = (ew_ver["episode_precision"] or 0) > (ew_plain["episode_precision"] or 0) and (ew_ver["recall"] or 0) >= 0.8 * (ew_plain["recall"] or 0)
    final_tier = tier_v if use_verifier else tier
    # ---- evaluation: val (selection), test_dev (seen period), holdout (fresh, once)
    days = (meta.window_id.to_numpy() * 300 // 86400)
    ev = {}
    for sp in ("val", "test_dev", "holdout"):
        mk = (meta.split2 == sp).to_numpy()
        ev[sp] = {"window": window_metrics(y[mk], prob[mk], final_tier[mk]), "early_warning": ew_metrics(scope, meta, final_tier != "low", sp)}
        for k in ("logreg", "lgbm"):
            pk = models[k].predict(X[mk], num_iteration=models[k].best_iteration) if k == "lgbm" else models[k].predict_proba(X[mk])[:, 1]
            ev[sp]["window"][f"pr_auc_{k}"] = float(average_precision_score(y[mk], pk)) if y[mk].sum() else None
        pers = X.loc[mk, "n_anom__max"].to_numpy() + 0.01 * X.loc[mk, "max_fused__max"].to_numpy()
        ev[sp]["window"]["pr_auc_persistence"] = float(average_precision_score(y[mk], pers)) if y[mk].sum() else None
        if sp == "holdout" and y[mk].sum():
            ev[sp]["window"]["pr_auc_95ci_days"] = bootstrap_prauc(y[mk], prob[mk], days[mk])
    # ---- reasons (SHAP for trees, coefficient x standardised value for logreg) for medium/high rows
    sel = np.where(final_tier != "low")[0]
    med = X[tr].median()
    reasons = [[] for _ in range(len(X))]
    if len(sel):
        Xs = X.iloc[sel]
        if choice in ("lgbm", "specialists"):
            import shap
            mdl = m_lgb if choice == "lgbm" else max(models["specialists"].values(), key=lambda m: m.best_score["valid_0"]["average_precision"])
            sv = shap.TreeExplainer(mdl).shap_values(Xs)
            sv = sv[1] if isinstance(sv, list) else sv
        else:
            sc = m_lr[:-1].transform(Xs)
            sv = sc * m_lr[-1].coef_[0]
        for j, i in enumerate(sel):
            top = np.argsort(-np.abs(sv[j]))[:3]
            reasons[i] = [{"feature": cols[k], "value": float(Xs.iat[j, k]) if np.isfinite(Xs.iat[j, k]) else 0.0,
                           "baseline": float(med.iloc[k]) if np.isfinite(med.iloc[k]) else None, "direction": "up" if sv[j][k] > 0 else "down",
                           "shap": round(float(sv[j][k]), 4),
                           "text": reason_text(cols[k], float(Xs.iat[j, k]) if np.isfinite(Xs.iat[j, k]) else 0.0,
                                               float(med.iloc[k]) if np.isfinite(med.iloc[k]) else None, sv[j][k] > 0)} for k in top]
    # ---- ETA on a rising proxy metric (n_corrected, n_error, n_retry_timeout), medium/high rows
    p99 = {m: float(np.nanpercentile(X.loc[tr, f"{m}__last"], 99)) for m in ("n_corrected", "n_error", "n_retry_timeout")}
    eta = np.full(len(X), np.nan); lo = np.full(len(X), np.nan); hi = np.full(len(X), np.nan)
    f = pd.read_parquet(out_dir() / "window_features_5m.parquet", columns=["window_id", "entity_type", "entity_id", "n_corrected", "n_error", "n_retry_timeout"])
    f = f[f.entity_type == scope].set_index(["entity_id", "window_id"]).sort_index()
    act = day2_splits().query("split2 != 'gap'").window_id.sort_values().to_numpy()
    posw = {w: i for i, w in enumerate(act)}
    for i in sel[:4000]:
        w, e = int(meta.window_id.iat[i]), meta.entity_id.iat[i]
        k = posw.get(w)
        if k is None:
            continue
        ws = act[max(0, k - c2["lookback_windows"] + 1): k + 1]
        best = None
        for m in ("n_corrected", "n_error", "n_retry_timeout"):
            try:
                ser = f.loc[e][m].reindex(ws).fillna(0).to_numpy()
            except KeyError:
                continue
            e_, ci = eta_minutes(ser, p99[m])
            if e_ is not None and (best is None or e_ < best[0]):
                best = (e_, ci)
        if best:
            eta[i], lo[i], hi[i] = best[0], best[1][0], best[1][1]
    P = pd.DataFrame({"window_id": meta.window_id.to_numpy(), "entity_type": scope, "entity_id": meta.entity_id.to_numpy(), "prob": prob.astype(float),
                      "risk_tier": final_tier, "risk_tier_unverified": tier, "top_features": [json.dumps(r) for r in reasons],
                      "risk_pattern": [pattern_of([x["feature"] for x in r]) if r else None for r in reasons],
                      "eta_minutes": eta, "eta_lo": lo, "eta_hi": hi, "split2": meta.split2.to_numpy(),
                      "model_version": f"{scope}-{choice}-{cal_kind}", "config_hash": cfg1()["config_hash"]})
    res[scope] = {"rows": len(X), "features": len(cols), "templates": info["templates"], "val_pr_auc_candidates": val_pr, "chosen": choice,
                  "calibration": cal_kind, "tiers": tiers, "verifier": {"used": bool(use_verifier), "val_without": ew_plain, "val_with": ew_ver},
                  "evaluation": ev, "seconds": round(time.time() - t0, 1),
                  "lgbm_top_features": dict(sorted(zip(cols, m_lgb.feature_importance("gain").tolist()), key=lambda kv: -kv[1])[:15])}
    return P, (X, meta, models, cols)


def leakage_and_horizon(res: dict) -> None:
    """Leakage demonstration (fatal templates that ARE the alert, as features) and a horizon sweep; validation only."""
    c2 = d2cfg()["predict"]
    out = {}
    for name, kw in (("honest", {}), ("leaky_templates_included", {"include_leaky": True})):
        X, meta, _ = build_frame("global", **kw)
        tr, va = (meta.split2 == "train").to_numpy(), (meta.split2 == "val").to_numpy()
        m = fit_lgbm(X[tr], meta.y[tr], X[va], meta.y[va], c2["seed"])
        out[name] = float(average_precision_score(meta.y[va], m.predict(X[va], num_iteration=m.best_iteration)))
    out["base_rate_val"] = float(meta.y[va].mean())
    out["explanation"] = ("The leaky templates are FATAL messages that are part of the alert burst itself (high precursor lift because they ARE the failure). "
                          "Any jump with them included is not predictive skill; the honest model excludes them.")
    dump_json(rep_dir() / "leakage.json", out)
    hz = {}
    for H in (15, 30, 60):
        X, meta, _ = build_frame("global", horizon_min=H)
        tr, va = (meta.split2 == "train").to_numpy(), (meta.split2 == "val").to_numpy()
        m = fit_lgbm(X[tr], meta.y[tr], X[va], meta.y[va], c2["seed"])
        hz[str(H)] = {"val_pr_auc": float(average_precision_score(meta.y[va], m.predict(X[va], num_iteration=m.best_iteration))), "base_rate": float(meta.y[va].mean())}
    res["leakage"] = out
    res["horizon_sweep_val"] = hz


def run(extras: bool = True) -> dict:
    t0 = time.time()
    res = {"protocol": "all choices on validation; test_dev = first 80% of the Day 1 test split (already seen in Day 1 comparisons); "
                       "holdout = last 20% of test, never used before, evaluated once", "holdout_start_window": int(day2_splits().attrs["holdout_start_window"])}
    preds = []
    for scope in d2cfg()["predict"]["scopes"]:
        P, _ = run_scope(scope, res)
        preds.append(P)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(out_dir() / "predictions.parquet", index=False)
    if extras:
        leakage_and_horizon(res)
    res["seconds"] = round(time.time() - t0, 1)
    dump_json(out_dir() / "eval_day2.json", res)
    for sc in d2cfg()["predict"]["scopes"]:
        r = res[sc]
        print(f"== {sc}: chosen {r['chosen']} ({r['calibration']}), verifier {r['verifier']['used']}, tiers {r['tiers']}")
        for sp, e in r["evaluation"].items():
            w, x = e["window"], e["early_warning"]
            print(f"   {sp:8s} PR-AUC {w['pr_auc']} (base {w['base_rate']:.4f}; lgbm {w['pr_auc_lgbm']}, logreg {w['pr_auc_logreg']}, persist {w['pr_auc_persistence']}) "
                  f"high {w['high_support']}/{w['high_precision']} med+ {w['medium_support']}/{w['medium_precision']} | "
                  f"EW {x['hits']}/{x['n_onsets']} lead {x['lead_median_min']} FA/day {x['false_alarms_per_day']:.2f} prec {x['episode_precision']}")
    if "leakage" in res:
        print("leakage:", res["leakage"]); print("horizon:", res["horizon_sweep_val"])
    return res


if __name__ == "__main__":
    import sys
    run(extras="--no-extras" not in sys.argv)
