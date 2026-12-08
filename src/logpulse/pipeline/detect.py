"""Step 4: detectors, fusion and severity (FR-D1-15..19, DR-08). No labels are read here.

Signals (each scaled to 0..1, 0 = normal):
  stat     robust z on n_lines, error_rate, n_new_templates, n_corrected, n_retry_timeout (baselines step)
  iforest  Isolation Forest on log1p template counts, fit on TRAIN windows per entity, fixed seed
  novelty  number of first-ever templates in the window, capped
  seq      n-gram next-event surprise over per-node event sequences, top-k transitions learned on TRAIN
Fusion: weighted mean of available signals (weights renormalise when a signal is missing).
Severity caps: not persistent, fewer than min_signals agreeing signals, or a pure volume spike -> at most "low".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import IsolationForest

from logpulse.config import proc

KEY = ["window_id", "entity_type", "entity_id"]
ZCOLS = {"n_lines": "z_lines", "error_rate": "z_err", "n_new_templates": "z_new", "n_corrected": "z_corr", "n_retry_timeout": "z_rt"}
SIGNALS = ["stat", "iforest", "novelty", "seq"]


def tail_score(raw_train: np.ndarray, raw: np.ndarray, floor: float) -> np.ndarray:
    """ECDF of the train distribution; only the extreme tail above `floor` counts: 0 = normal, 1 = beyond the train max."""
    ref = np.sort(raw_train[~np.isnan(raw_train)])
    if len(ref) < 50:
        return np.full(len(raw), np.nan)
    p = np.searchsorted(ref, raw, side="right") / len(ref)
    return np.where(np.isnan(raw), np.nan, np.clip((p - floor) / (1 - floor), 0, 1))


def stat_signal(cfg, out) -> pd.DataFrame:
    b = pd.read_parquet(out / "baselines_5m.parquet", columns=KEY + ["metric", "z_robust"])
    z = b.pivot_table(index=KEY, columns="metric", values="z_robust", dropna=False).rename(columns=ZCOLS)
    z = z.reindex(columns=list(ZCOLS.values())).fillna(0.0).reset_index()     # NaN = warm-up -> silent
    zt = cfg["detect"]["z_threshold"]
    z["zmax"] = z[list(ZCOLS.values())].max(axis=1)
    z["s_stat"] = ((z["zmax"] - zt) / zt).clip(0, 1)                         # z = 3.5 -> 0, z = 7 -> 1
    return z


def iforest_signal(cfg, out, split_of) -> pd.DataFrame:
    cnt = pl.read_parquet(out / "template_counts_5m.parquet").to_pandas()
    rows = []
    for (et, eid), g in cnt.groupby(["entity_type", "entity_id"]):
        X = np.log1p(g.pivot_table(index="window_id", columns="event_id", values="count", fill_value=0))
        tr = X.index.map(split_of).to_numpy() == "train"
        if tr.sum() < 200:
            continue                                                          # too little training data for this entity
        m = IsolationForest(n_estimators=cfg["detect"]["iforest"]["n_estimators"], random_state=cfg["detect"]["iforest"]["seed"], n_jobs=-1).fit(X[tr])
        raw = -m.score_samples(X)                                             # higher = more anomalous
        rows.append(pd.DataFrame({"window_id": X.index, "entity_type": et, "entity_id": eid,
                                  "s_iforest": tail_score(raw[tr], raw, cfg["detect"]["tail_floor"])}))
    return pd.concat(rows, ignore_index=True)


def seq_signal(cfg, out, split_of) -> pd.DataFrame:
    W, k = cfg["windows"]["primary_s"], cfg["detect"]["seq_top_k"]
    st = pl.read_parquet(out / "bgl_structured.parquet", columns=["seq", "epoch", "node", "event_id", "component", "rack"])
    st = (st.sort("node", "seq").with_columns(pl.col("event_id").shift(1).over("node").alias("prev"), (pl.col("epoch") // W).alias("window_id"))
            .filter(pl.col("prev").is_not_null()))
    trw = pl.Series([w for w, s in split_of.items() if s == "train"], dtype=pl.Int64)
    top = (st.filter(pl.col("window_id").is_in(trw.implode())).group_by("prev", "event_id").len()
             .sort(["prev", "len", "event_id"], descending=[False, True, False])
             .group_by("prev", maintain_order=True).head(k).select("prev", "event_id").with_columns(pl.lit(False).alias("surprise")))
    st = st.join(top, on=["prev", "event_id"], how="left").with_columns(pl.col("surprise").fill_null(True))
    res = []
    for et, expr in (("global", pl.lit("all")), ("component", pl.col("component")), ("rack", pl.col("rack"))):
        res.append(st.with_columns(expr.alias("entity_id")).group_by("window_id", "entity_id")
                     .agg(pl.col("surprise").mean().alias("raw")).with_columns(pl.lit(et).alias("entity_type")))
    r = pl.concat(res).to_pandas()
    r["s_seq"] = np.nan
    for _, g in r.groupby(["entity_type", "entity_id"]):                      # normalise per ENTITY
        istr = g["window_id"].map(split_of).to_numpy() == "train"
        r.loc[g.index, "s_seq"] = tail_score(g["raw"].to_numpy()[istr], g["raw"].to_numpy(), cfg["detect"]["tail_floor"])
    return r[KEY + ["s_seq"]]


def fuse(d: pd.DataFrame, cfg: dict, active_rank: dict[int, int], use: list[str] | None = None) -> pd.DataFrame:
    """Fused score, signal count, persistence and severity. `use` restricts the signals (detector ablation).

    active_rank maps window_id -> position among NON-GAP windows. Real-data fix: 77% of BGL's 5-minute steps are
    collection gaps, so "the previous 2 windows" means the previous 2 ACTIVE windows (same convention as baselines).
    """
    use = use or SIGNALS
    w = cfg["detect"]["weights"]
    S = {k: d[f"s_{k}"] for k in use}
    num = sum(w[k] * S[k].fillna(0) for k in S)
    den = sum(w[k] * S[k].notna() for k in S)
    d = d.copy()
    d["score_fused"] = (num / den.replace(0, np.nan)).fillna(0.0).clip(0, 1)
    d["n_signals"] = sum((S[k].fillna(0) > 0).astype(int) for k in S)
    # persistence: active now AND active in at least 1 of the previous 2 windows of the same entity
    d["_r"] = d["window_id"].map(active_rank)
    act = d.loc[d.n_signals > 0, ["_r", "entity_type", "entity_id"]]
    prev = pd.concat([act.assign(_r=act._r + j) for j in (1, 2)]).drop_duplicates()
    prev["_p"] = True
    d = d.merge(prev, on=["_r", "entity_type", "entity_id"], how="left")
    d["persistent"] = (d["n_signals"] > 0) & d["_p"].fillna(False).astype(bool)
    d = d.drop(columns=["_p", "_r"])
    cuts, zt = cfg["detect"]["severity_cuts"], cfg["detect"]["z_threshold"]
    sev = np.where(d.score_fused >= cuts["high"], "high", np.where(d.score_fused >= cuts["medium"], "medium", "low"))
    d["only_volume"] = (d.z_err < zt) & (d.z_corr < zt) & (d.z_rt < zt) & (d.n_new_templates == 0) & (d.z_lines >= zt)   # volume spike, flat error ratio
    d["cap_reason"] = np.select([~d.persistent, d.n_signals < cfg["detect"]["min_signals"], d.only_volume],
                                ["not persistent", "one signal", "volume only"], default="passed")
    d["severity"] = np.where(d.cap_reason != "passed", "low", sev)
    return d


def run(cfg: dict) -> dict:
    out = proc(cfg)
    tl = pd.read_parquet(out / "timeline_5m.parquet")
    split_of = dict(zip(tl.window_id, tl.split))
    f = pd.read_parquet(out / "window_features_5m.parquet", columns=KEY + ["n_new_templates", "n_lines", "error_rate", "n_corrected", "n_retry_timeout"])
    f = f[f.entity_type.isin(["global", "component", "rack"])]
    d = (f.merge(stat_signal(cfg, out), on=KEY, how="left").merge(iforest_signal(cfg, out, split_of), on=KEY, how="left")
          .merge(seq_signal(cfg, out, split_of), on=KEY, how="left"))
    for c in ZCOLS.values():
        d[c] = d[c].fillna(0.0)
    d["s_stat"] = d["s_stat"].fillna(0.0)
    d["s_novelty"] = (d["n_new_templates"] / cfg["detect"]["novelty_cap"]).clip(0, 1)
    # warm-up: the first baseline_min_periods ACTIVE windows have no baseline yet -> stay silent
    ng = tl.loc[~tl.is_gap, "window_id"].to_numpy()
    warm_end = ng[min(cfg["windows"]["baseline_min_periods"], len(ng) - 1)]
    warm = d["window_id"] < warm_end
    d.loc[warm, ["s_stat", "s_iforest", "s_seq", "s_novelty"]] = 0.0
    d = fuse(d, cfg, {int(w): i for i, w in enumerate(ng)})
    d = d[(d.n_signals >= 1) & (d.score_fused >= cfg["detect"]["min_report"])].copy()
    d = d.merge(tl[["window_id", "window_start", "split"]], on="window_id")
    d["anomaly_id"] = d.entity_type + ":" + d.entity_id + ":" + d.window_id.astype(str)
    d["config_hash"] = cfg["config_hash"]
    d = d.rename(columns={"s_stat": "score_stat", "s_iforest": "score_iforest", "s_novelty": "score_novelty", "s_seq": "score_seq"})
    from logpulse.pipeline.evidence import attach
    d = attach(cfg, d)
    cols = ["anomaly_id", "window_id", "window_start", "entity_type", "entity_id", "score_fused", "score_stat", "score_iforest",
            "score_novelty", "score_seq", "n_signals", "persistent", "severity", "cap_reason", "z_lines", "z_err", "z_new", "z_corr", "z_rt",
            "n_lines", "error_rate", "n_corrected", "n_retry_timeout", "n_new_templates", "top_templates", "evidence_line_ids", "split", "config_hash"]
    d = d[cols].sort_values(["window_id", "entity_type", "entity_id"]).reset_index(drop=True)
    d.to_parquet(out / "anomalies.parquet", index=False)
    tab = d.groupby(["split", "severity"]).size().unstack(fill_value=0)
    print(tab)
    return {"anomalies": len(d), "by_split_severity": {f"{s}/{v}": int(n) for (s, v), n in d.groupby(["split", "severity"]).size().items()}}
