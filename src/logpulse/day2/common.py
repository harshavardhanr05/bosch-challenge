"""Shared Day 2 helpers: config, the default alarm rule, the Day 2 splits (with the fresh holdout) and an LLM budget guard."""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from logpulse.config import ROOT, load_config, proc, reports


@functools.lru_cache(maxsize=1)
def d2cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "day2.yaml").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def topology() -> dict:
    return yaml.safe_load((ROOT / "config" / "topology.yaml").read_text(encoding="utf-8"))


def cfg1() -> dict:
    return load_config()


def out_dir() -> Path:
    return proc(cfg1())


def rep_dir() -> Path:
    p = reports(cfg1())
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- alarm rule
def apply_alarm_rule(an: pd.DataFrame, rule: str | None = None) -> pd.DataFrame:
    """Return the anomalies table with `severity` set by the chosen alarm rule (default: adaptive). Keeps `severity_fixed`."""
    rule = rule or d2cfg()["alarm_rule"]
    an = an.copy()
    if "severity_fixed" not in an:
        an["severity_fixed"] = an["severity"]
    p = out_dir() / "alarms_adaptive.parquet"
    if rule != "adaptive" or not p.exists():
        return an
    ada = pd.read_parquet(p)
    j = an[["window_id"]].merge(ada, on="window_id", how="left")
    thr = np.fmax(j.adaptive_thr.to_numpy(), j["floor"].to_numpy())
    thr = np.where(np.isnan(thr), 1.0, thr)
    alarm = (an.cap_reason.to_numpy() == "passed") & (an.score_fused.to_numpy() >= thr)
    hi = load_config()["detect"]["severity_cuts"]["high"]
    an["severity"] = np.where(alarm & (an.score_fused.to_numpy() >= hi), "high", np.where(alarm, "medium", "low"))
    return an


# ---------------------------------------------------------------- splits with a fresh holdout
@functools.lru_cache(maxsize=1)
def day2_splits() -> pd.DataFrame:
    """timeline_5m plus `split2`: train / val / test_dev / holdout (last share of the test split's non-gap windows) / purge / gap."""
    tl = pd.read_parquet(out_dir() / "timeline_5m.parquet")
    tl["split2"] = tl.split.where(~tl.is_gap, "gap")
    te = tl[(tl.split == "test") & ~tl.is_gap].window_id.sort_values().to_numpy()
    cut = te[int(len(te) * (1 - d2cfg()["holdout"]["share_of_test"]))]
    tl.loc[(tl.split == "test") & ~tl.is_gap, "split2"] = np.where(tl.loc[(tl.split == "test") & ~tl.is_gap, "window_id"] >= cut, "holdout", "test_dev")
    tl.attrs["holdout_start_window"] = int(cut)
    return tl


def onsets(scope: str = "global") -> pd.DataFrame:
    on = pd.read_parquet(out_dir() / "onsets.parquet")
    on = on[on.scope == scope].sort_values("onset_epoch").reset_index(drop=True)
    W = cfg1()["windows"]["primary_s"]
    s2 = day2_splits().set_index("window_id").split2
    on["split2"] = (on.onset_epoch // W).map(s2).fillna(on.split)
    return on


# ---------------------------------------------------------------- LLM with a per-run budget
class LLMBudget:
    """Wraps logpulse.llm.complete with a hard cap on *new* (uncached) calls for one run. Cached replies are free."""

    def __init__(self, cap: int | None = None):
        from logpulse import llm
        self.llm, self.cap = llm, cap if cap is not None else d2cfg()["llm"]["max_calls_per_run"]
        self.start = dict(llm.CALLS)

    @property
    def used(self) -> int:
        return self.llm.CALLS["made"] - self.start.get("made", 0)

    def available(self) -> bool:
        return self.llm.provider(cfg1()) != "none"

    def ask(self, prompt: str) -> str | None:
        if not self.available():
            return None
        if self.used >= self.cap and not self._cached(prompt):
            return None                                                 # budget spent: caller falls back to templates
        return self.llm.complete(cfg1(), prompt)

    def ask_json(self, prompt: str) -> dict | None:
        return self.llm.parse_json(self.ask(prompt))

    def _cached(self, prompt: str) -> bool:
        import hashlib
        c = cfg1()
        prov, mdl = self.llm.provider(c), self.llm.model(c)
        p = prompt[: c["llm"]["max_prompt_tokens"] * 4]
        key = hashlib.sha256(f"{prov}|{mdl}|{self.llm.SYSTEM}|{p}".encode()).hexdigest()
        return (self.llm._cache_dir(c) / f"{key}.json").exists()

    def status(self) -> dict:
        return {"provider": self.llm.provider(cfg1()), "model": self.llm.model(cfg1()), "new_calls": self.used, "cap": self.cap,
                "cached_hits": self.llm.CALLS["cached"] - self.start.get("cached", 0), "failed": self.llm.CALLS["failed"] - self.start.get("failed", 0)}


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
