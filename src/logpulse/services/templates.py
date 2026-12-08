"""search_templates tool: keyword match over template text and names (embedding retrieval is added on Day 2)."""
from __future__ import annotations

import functools
import re

import pandas as pd

from logpulse.config import proc
from logpulse.services.common import default_cfg, fail, ok, py


@functools.lru_cache(maxsize=2)
def _table(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def template_table(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or default_cfg()
    return _table(str(proc(cfg) / "templates.parquet"))


def template_names(cfg: dict | None = None) -> dict[int, str]:
    t = template_table(cfg)
    return dict(zip(t.event_id.astype(int), t.name))


def search_templates(query: str, k: int = 10, cfg: dict | None = None) -> dict:
    try:
        if not isinstance(query, str) or len(query) > 200:
            return fail("query must be a string of at most 200 characters")
        k = max(1, min(int(k), 100))
        t = template_table(cfg)
        words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 1]
        if not words:
            return ok([])
        text = (t.template.fillna("") + " " + t.name.fillna("")).str.lower()
        score = sum(text.str.contains(re.escape(w)).astype(int) for w in words)
        r = t.assign(score=score)
        r = r[r.score > 0].sort_values(["score", "n_lines"], ascending=False).head(k)
        cols = ["event_id", "name", "template", "n_lines", "top_component", "error_share", "is_corrected_err", "is_retry_timeout", "is_restart", "score"]
        return ok([{c: py(v) for c, v in row.items()} for row in r[cols].to_dict("records")])
    except Exception as e:
        return fail(e)
