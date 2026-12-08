"""Improvements 1 and 2, chosen on VALIDATION only, then test evaluated once (test use #3, disclosed).

1. Wider objective: pick the medium cut by early warnings + detection within 30 min of onset, under a 1.5 false-alarm/day budget
   (the frozen Day 1 tune optimised early warning only).
2. Learned fusion: logistic regression trained on the TRAIN split (target: onset within 30 min) over detector scores, z-scores,
   restart / precursor counts and recent history. Its threshold per alarm budget is chosen on validation, then applied to test.
Writes data/processed/eval_improved.json. Does not modify anomalies.parquet. Run: python -m logpulse.pipeline.improve
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from logpulse.config import load_config, proc
from logpulse.pipeline.evaluate import early_warning
from logpulse.pipeline.precursors import window_labels


def detection(q: np.ndarray, on: pd.DataFrame, split: str, W: int, within_min: int = 30) -> dict:
    """Share of onsets with a qualifying window in [onset window, onset + within_min], and median minutes after onset."""
    q = np.sort(np.unique(q))
    lat = []
    for t in on[(on.scope == "global") & (on.split == split)].onset_epoch:
        w0 = t // W
        m = q[(q >= w0) & (q <= w0 + within_min * 60 // W)]
        lat.append(((m.min() + 1) * W - t) / 60 if len(m) else np.nan)
    lat = np.array(lat)
    return {"detected": float(np.isfinite(lat).mean()), "median_min_after_onset": float(np.nanmedian(lat)) if np.isfinite(lat).any() else None}


def row(name, q, on, tl, W, split):
    e = early_warning(q, on, tl, split, W, 60)
    d = detection(q, on, split, W)
    return {"variant": name, "split": split, "early_recall": e["recall"], "early_hits": e["hits"], "n_onsets": e["n_onsets"],
            "lead_median_min": e["lead_median_min"], "detected_30m": d["detected"], "detect_median_min": d["median_min_after_onset"],
            "false_alarms_per_day": e["false_alarms_per_day"], "episode_precision": e["episode_precision"]}


def throttle(al: pd.DataFrame, W: int, cooldown_min: int | None, k_per_day: int | None) -> np.ndarray:
    """Causal alarm throttling. al: qualifying rows (window_id, entity_type, entity_id, score_fused).
    Cooldown: after an alarm on an entity, that entity stays silent for cooldown_min. Daily budget: at most k alarms per
    UTC day, in time order (first come first served, so no look-ahead). Returns the surviving window ids."""
    al = al.sort_values(["window_id", "score_fused"], ascending=[True, False])
    last: dict[tuple, int] = {}
    per_day: dict[int, int] = {}
    keep = []
    cd = None if cooldown_min is None else cooldown_min * 60 // W
    for w, et, eid in zip(al.window_id.to_numpy(), al.entity_type.to_numpy(), al.entity_id.to_numpy()):
        key = (et, eid)
        if cd is not None and key in last and w - last[key] <= cd:
            continue
        day = int(w * W // 86400)
        if k_per_day is not None and per_day.get(day, 0) >= k_per_day:
            continue
        last[key] = w
        per_day[day] = per_day.get(day, 0) + 1
        keep.append(w)
    return np.array(keep, dtype=np.int64)


def features(cfg, out, W) -> pd.DataFrame:
    tl = pd.read_parquet(out / "timeline_5m.parquet")
    X = tl.loc[~tl.is_gap, ["window_id"]].sort_values("window_id").reset_index(drop=True)
    f = pd.read_parquet(out / "window_features_5m.parquet")
    num = [c for c in f.columns if c not in ("window_id", "entity_type", "entity_id")]
    X = X.join(f[f.entity_type == "global"].set_index("window_id")[num].add_prefix("g_"), on="window_id")
    X = X.join(f[f.entity_type == "rack"].groupby("window_id")[["n_error", "n_corrected", "n_retry_timeout", "n_restart"]].max().add_prefix("rmax_"), on="window_id")
    c = f[f.entity_type == "component"].pivot(index="window_id", columns="entity_id", values="n_lines").add_prefix("c_lines_")
    X = X.join(c, on="window_id")
    an = pd.read_parquet(out / "anomalies.parquet", columns=["window_id", "score_fused", "score_stat", "score_iforest", "score_novelty", "score_seq",
                                                              "z_lines", "z_err", "z_corr", "z_rt", "z_new", "n_signals"])
    agg = an.groupby("window_id").agg({k: "max" for k in an.columns if k != "window_id"}).add_prefix("d1_")
    X = X.join(agg, on="window_id")
    pre = pd.read_parquet(out / "precursors.parquet")
    pids = pre.loc[pre.q_value < 0.05, "event_id"].tolist()                      # mined on TRAIN only
    tc = pd.read_parquet(out / "template_counts_5m.parquet")
    X = X.join(tc[tc.event_id.isin(pids)].groupby("window_id")["count"].sum().rename("n_precursor"), on="window_id")
    X = X.fillna({k: 0 for k in X.columns if k != "window_id" and not k.startswith("g_error_rate")})
    for col in ["g_n_error", "g_n_restart", "g_n_corrected", "n_precursor", "d1_score_fused", "d1_score_seq"]:
        for k in (3, 12):
            X[f"{col}_sum{k}"] = X[col].rolling(k, min_periods=1).sum()          # current + past active windows only
    last = X.window_id.where(X.g_n_restart > 0).ffill()
    X["min_since_restart"] = ((X.window_id - last) * W / 60).fillna(1e5).clip(upper=1e5)
    X["gap_before_min"] = (X.window_id.diff().fillna(1) - 1) * W / 60
    return X


def run(cfg: dict) -> dict:
    out, W = proc(cfg), cfg["windows"]["primary_s"]
    tl = pd.read_parquet(out / "timeline_5m.parquet")
    on = pd.read_parquet(out / "onsets.parquet")
    an = pd.read_parquet(out / "anomalies.parquet")
    base = json.loads((out / "eval_day1_tuned.json").read_text())
    budget = 1.5
    res = {"protocol": "chosen on validation only; test evaluated once with the frozen choices (test use #3 overall)", "rows": []}

    # ---- current frozen rule (reference)
    q0 = an.loc[an.severity.isin(["medium", "high"]), "window_id"].to_numpy()
    for sp in ("val", "test"):
        res["rows"].append(row("Day 1 frozen (cut %.2f, early-warning objective)" % base["frozen"]["medium_cut"], q0, on, tl, W, sp))

    # ---- 1. wider objective: re-pick the cut on val (same caps), score = early hits + share detected within 30 min
    cuts = cfg["detect"]["severity_cuts"]
    passed = an.cap_reason == "passed"
    best = None
    for cut in np.round(np.arange(0.30, 0.81, 0.05), 2):
        q = an.loc[passed & (an.score_fused >= cut), "window_id"].to_numpy()
        r = row("", q, on, tl, W, "val")
        if r["false_alarms_per_day"] <= budget:
            obj = r["early_recall"] + r["detected_30m"]
            if best is None or obj > best[0] + 1e-12:
                best = (obj, float(cut))
    cut1 = best[1]
    q1 = an.loc[passed & (an.score_fused >= cut1), "window_id"].to_numpy()
    for sp in ("val", "test"):
        res["rows"].append(row(f"1. wider objective (cut {cut1:.2f})", q1, on, tl, W, sp))
    res["wider_objective"] = {"cut": cut1, "budget_fa_per_day": budget, "objective": "early recall + detected within 30 min", "severity_cuts": cuts}

    # ---- 4. adaptive threshold for drift: alarm when the window's best capped-and-passed score is above the q-quantile of
    #         the SAME score over the previous 7 days (time-based, strictly past: closed='left'), and above a floor cut.
    #         No labels involved. q and floor chosen on VAL (max early + detected under the 1.5/day budget).
    act = tl.loc[~tl.is_gap, ["window_id", "window_start"]].sort_values("window_id")
    sw = an.loc[passed].groupby("window_id").score_fused.max()
    ser = pd.Series(act.window_id.map(sw).fillna(0.0).to_numpy(), index=pd.DatetimeIndex(act.window_start))
    wid = act.window_id.to_numpy()
    best, trail = None, {}
    for q in (0.95, 0.97, 0.98, 0.99, 0.995):
        trail[q] = ser.rolling("7D", closed="left", min_periods=288).quantile(q).to_numpy()
        for floor in (0.30, 0.40, 0.50):
            alarm = wid[(ser.to_numpy() >= np.nan_to_num(trail[q], nan=1.0)) & (ser.to_numpy() >= floor) & (ser.to_numpy() > 0)]
            r = row("", alarm, on, tl, W, "val")
            if r["false_alarms_per_day"] <= budget and (best is None or r["early_recall"] + r["detected_30m"] > best[0] + 1e-12):
                best = (r["early_recall"] + r["detected_30m"], q, floor)
    if best:
        _, q, floor = best
        alarm = wid[(ser.to_numpy() >= np.nan_to_num(trail[q], nan=1.0)) & (ser.to_numpy() >= floor) & (ser.to_numpy() > 0)]
        res["adaptive"] = {"quantile": q, "floor": floor, "window": "trailing 7 days, past only"}
        # per-window threshold for the dashboard (default alarm rule): a row alarms when it passed the caps and its score >= max(thr, floor)
        pd.DataFrame({"window_id": wid, "adaptive_thr": np.nan_to_num(trail[q], nan=1.0), "floor": floor}).to_parquet(out / "alarms_adaptive.parquet", index=False)
        for sp in ("val", "test"):
            res["rows"].append(row(f"4. adaptive threshold (7-day q{q}, floor {floor})", alarm, on, tl, W, sp))

    # ---- 3. cooldown + daily alarm budget on top of rules 0 and 1. Chosen on VAL: lowest false alarms/day that keeps
    #         >= 90% of the rule's own val objective (early recall + detected within 30 min).
    res["throttle"] = {}
    for name, mask in (("Day 1 frozen", an.severity.isin(["medium", "high"])), (f"wider objective", passed & (an.score_fused >= cut1))):
        al = an.loc[mask, ["window_id", "entity_type", "entity_id", "score_fused"]]
        ref = row("", al.window_id.to_numpy(), on, tl, W, "val")
        ref_obj = ref["early_recall"] + ref["detected_30m"]
        best = None
        for cdm in (None, 30, 60, 120, 240):
            for k in (None, 1, 2, 3, 5, 10):
                if cdm is None and k is None:
                    continue
                r = row("", throttle(al, W, cdm, k), on, tl, W, "val")
                if r["early_recall"] + r["detected_30m"] >= 0.9 * ref_obj and (best is None or r["false_alarms_per_day"] < best[0] - 1e-9):
                    best = (r["false_alarms_per_day"], cdm, k)
        if best is None:
            continue
        _, cdm, k = best
        res["throttle"][name] = {"cooldown_min": cdm, "alarms_per_day": k}
        q = throttle(al, W, cdm, k)
        for sp in ("val", "test"):
            res["rows"].append(row(f"3. {name} + cooldown {cdm or '-'} min, max {k or '-'}/day", q, on, tl, W, sp))

    # ---- 2. learned fusion (logistic regression), trained on TRAIN windows, thresholds chosen on VAL per alarm budget
    X = features(cfg, out, W)
    feats = [c for c in X.columns if c != "window_id"]
    tr = X.merge(window_labels(cfg, "train").to_pandas(), on="window_id")
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1))
    lr.fit(tr[feats], tr.y.astype(int))
    X["p_learned"] = lr.predict_proba(X[feats])[:, 1]
    split = dict(zip(tl.window_id, tl.split))
    X["split"] = X.window_id.map(split)
    prauc = {}
    for sp in ("val", "test"):
        lab = X.merge(window_labels(cfg, sp).to_pandas(), on="window_id")
        dl = lab.d1_score_fused.fillna(0)
        prauc[sp] = {"base_rate": float(lab.y.mean()), "learned": float(average_precision_score(lab.y, lab.p_learned)),
                     "day1_fused": float(average_precision_score(lab.y, dl))}
    res["pr_auc"] = prauc
    res["learned"] = {}
    for b in (1.5, 5.0, 10.0):
        pv = X[X.split == "val"]
        thr, bestr = None, None
        for t in np.unique(np.quantile(pv.p_learned, np.linspace(0.5, 0.9995, 300))):
            r = row("", pv.window_id[pv.p_learned >= t].to_numpy(), on, tl, W, "val")
            if r["false_alarms_per_day"] <= b and (bestr is None or r["early_recall"] + r["detected_30m"] > bestr):
                thr, bestr = float(t), r["early_recall"] + r["detected_30m"]
        if thr is None:
            continue
        res["learned"][str(b)] = thr
        q2 = X.window_id[X.p_learned >= thr].to_numpy()
        for sp in ("val", "test"):
            res["rows"].append(row(f"2. learned fusion, budget {b:g}/day", q2, on, tl, W, sp))
    coef = pd.Series(lr[-1].coef_[0], index=feats)
    res["top_features"] = {k: round(float(v), 3) for k, v in coef.reindex(coef.abs().sort_values(ascending=False).index).head(10).items()}
    (out / "eval_improved.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    r = run(load_config())
    print(pd.DataFrame(r["rows"]).round(3).to_string(index=False))
    print("PR-AUC:", r["pr_auc"])
    print("top features:", r["top_features"])
