"""Step 4/5: early-warning evaluation on validation and test (FR-D1-21, SRS 9.3).

Onset recall at 60 min: share of onsets with a qualifying anomaly (severity >= medium) that is KNOWN (window ended)
within the 60 minutes before the onset. Lead time: onset minus start of the earliest such window.
False alarms per day: alert episodes (qualifying windows merged) with no onset within 60 min after they start,
outside alert bursts, divided by the days of non-gap time in the split.
Reads labels (onsets): this is evaluation code.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from logpulse.config import figures, proc  # noqa: E402

SEV = {"low": 0, "medium": 1, "high": 2}


def episodes(wins: np.ndarray, merge_gap: int = 2) -> list[tuple[int, int]]:
    """Merge qualifying windows (sorted ids) into episodes: [(start_window, end_window)]."""
    eps, s, p = [], None, None
    for w in wins:
        if s is None:
            s = p = w
        elif w - p <= merge_gap:
            p = w
        else:
            eps.append((s, p))
            s = p = w
    return eps + ([(s, p)] if s is not None else [])


def early_warning(qual_windows: np.ndarray, onsets: pd.DataFrame, tl: pd.DataFrame, split: str, W: int, lookback_min: int) -> dict:
    """qual_windows: window ids that hold at least one qualifying anomaly (any entity)."""
    sw = tl[(tl.split == split) & ~tl.is_gap].window_id.to_numpy()
    q = np.unique(qual_windows[np.isin(qual_windows, sw)])
    og = onsets[onsets.scope == "global"].sort_values("onset_epoch")
    onx = og[og.split == split].onset_epoch.to_numpy()
    qe = (q + 1) * W                                                    # time the alert becomes known
    lead, hit, per_onset = [], 0, []
    for t in onx:
        m = (qe <= t) & (qe > t - lookback_min * 60)
        if m.any():
            hit += 1
            lead.append((t - q[m].min() * W) / 60)
        per_onset.append(bool(m.any()))
    eps = episodes(q)
    b0 = og.onset_epoch.to_numpy()
    b1 = b0 + og.duration_s.fillna(0).to_numpy()
    false = tp = 0
    for s, _ in eps:
        s_t = s * W
        k = np.searchsorted(b0, s_t + 60, side="right") - 1          # last burst starting before s_t + 60
        if k >= 0 and b0[k] - 60 <= s_t <= b1[k]:
            continue                                                     # inside an alert burst: neither early warning nor false alarm
        if ((onx > s_t) & (onx <= s_t + lookback_min * 60)).any():
            tp += 1
        else:
            false += 1
    days = max(len(sw) * W / 86400, 1e-9)
    return {"split": split, "n_onsets": int(len(onx)), "hits": hit, "recall": hit / len(onx) if len(onx) else None,
            "lead_median_min": float(np.median(lead)) if lead else None,
            "lead_iqr_min": [float(np.percentile(lead, 25)), float(np.percentile(lead, 75))] if lead else None,
            "lead_list": [round(x, 1) for x in lead], "episodes": tp + false, "true_episodes": tp, "false_alarms": false,
            "episode_precision": tp / (tp + false) if tp + false else None, "false_alarms_per_day": false / days,
            "active_days": round(days, 2), "per_onset_hit": per_onset}


def qualifying(an: pd.DataFrame, min_sev: str = "medium") -> np.ndarray:
    return an.loc[an.severity.map(SEV) >= SEV[min_sev], "window_id"].to_numpy()


def ablation(cfg: dict, an: pd.DataFrame, on, tl, W, lb, cut: float) -> list[dict]:
    """Each detector alone (score >= cut on any entity) against the fused rule (SHOULD part of FR-D1-21)."""
    rows = []
    variants = {f"{k} alone": an[f"score_{k}"].fillna(0) >= cut for k in ("stat", "iforest", "novelty", "seq")}
    variants["fused, no caps"] = an.score_fused >= cut
    variants["fused + caps (LogPulse)"] = an.persistent & (an.n_signals >= cfg["detect"]["min_signals"]) & (an.cap_reason == "passed") & (an.score_fused >= cut)
    for name, m in variants.items():
        for s in ("val", "test"):
            r = early_warning(an.loc[m, "window_id"].to_numpy(), on, tl, s, W, lb)
            rows.append({"variant": name, "split": s, **{k: r[k] for k in ("n_onsets", "recall", "lead_median_min", "false_alarms_per_day", "episode_precision")}})
    return rows


def chart(res: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for s, c in (("val", "#dd8452"), ("test", "#4c72b0")):
        r = res[s]
        if r["lead_list"]:
            axes[0].hist(r["lead_list"], bins=range(0, 70, 5), alpha=0.6, color=c, label=f"{s}: {r['hits']}/{r['n_onsets']} onsets warned")
    axes[0].set_title("Lead time of the earliest qualifying anomaly before an onset")
    axes[0].set_xlabel("minutes before onset")
    axes[0].set_ylabel("onsets")
    axes[0].legend(fontsize=8)
    names = ["recall", "episode_precision"]
    x = np.arange(len(names))
    for i, (s, c) in enumerate((("val", "#dd8452"), ("test", "#4c72b0"))):
        axes[1].bar(x + i * 0.35, [res[s][n] or 0 for n in names], 0.35, color=c, label=f"{s} (FA/day {res[s]['false_alarms_per_day']:.2f})")
    axes[1].set_xticks(x + 0.17, ["onset recall @60m", "episode precision"])
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Early-warning quality (severity >= medium)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(cfg: dict) -> dict:
    out, W, lb = proc(cfg), cfg["windows"]["primary_s"], cfg["eval"]["lookback_minutes"]
    an = pd.read_parquet(out / "anomalies.parquet")
    if "severity_default" in an:                                     # tune already ran: evaluate the default cuts
        an = an.assign(severity=an["severity_default"])
    on = pd.read_parquet(out / "onsets.parquet")
    tl = pd.read_parquet(out / "timeline_5m.parquet")
    res = {s: early_warning(qualifying(an), on, tl, s, W, lb) for s in ("val", "test")}
    res["severity_cuts"] = cfg["detect"]["severity_cuts"]
    res["note"] = "default severity cuts from config; see eval_day1_tuned.json for the validation-tuned, frozen cut"
    (out / "eval_day1.json").write_text(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "per_onset_hit"} if isinstance(v, dict) and "split" in v else v)
                                                    for k, v in res.items()}, indent=1))
    chart(res, figures(cfg) / "09_early_warning.png")
    info = {s: {k: res[s][k] for k in ("n_onsets", "recall", "lead_median_min", "false_alarms_per_day", "episode_precision")} for s in ("val", "test")}
    print(info)
    return info
