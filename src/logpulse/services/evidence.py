"""get_evidence tool: the ONLY tool that returns raw log text. Capped at 50 line ids. Read-only, parameterised SQL."""
from __future__ import annotations

from logpulse.services.common import con, default_cfg, fail, ok, parquet, py

MAX_IDS = 50


def get_evidence(line_ids: list[int], cfg: dict | None = None) -> dict:
    try:
        cfg = cfg or default_cfg()
        ids = [int(i) for i in list(line_ids)[:MAX_IDS]]          # int() rejects injection attempts like "1; DROP"
        if not ids:
            return ok([])
        sql = (f"SELECT s.line_id, s.ts, s.node, s.component, s.level, s.event_id, t.name AS template_name, s.content "
               f"FROM read_parquet('{parquet(cfg, 'bgl_structured.parquet')}') s "
               f"LEFT JOIN read_parquet('{parquet(cfg, 'templates.parquet')}') t USING (event_id) "
               f"WHERE s.line_id IN (SELECT UNNEST(?::BIGINT[])) ORDER BY s.seq")
        df = con().execute(sql, [ids]).df()
        rows = [{k: py(v) for k, v in r.items()} for r in df.to_dict("records")]
        for r in rows:
            r["content"] = (r["content"] or "")[:500]
        return ok(rows)
    except Exception as e:
        return fail(e)
