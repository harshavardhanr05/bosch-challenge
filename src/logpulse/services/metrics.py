"""query_metrics tool: one metric series for one entity, with baseline median and bands when available."""
from __future__ import annotations

from logpulse.services.common import MAX_ROWS, con, default_cfg, fail, ok, parquet, py, to_window

METRICS = {"n_lines", "n_error", "error_rate", "n_warning", "n_distinct_nodes", "n_distinct_templates", "n_new_templates",
           "template_entropy", "top_template_share", "n_corrected", "n_retry_timeout", "n_restart"}
BASELINED = {"n_lines", "error_rate", "n_new_templates", "n_corrected"}
ENTITY_TYPES = {"global", "component", "rack", "midplane"}


def query_metrics(entity_type: str, entity_id: str, metric: str, start=None, end=None, window: str = "5m",
                  cfg: dict | None = None, max_rows: int = MAX_ROWS) -> dict:
    try:
        cfg = cfg or default_cfg()
        if metric not in METRICS:                                  # whitelist: the metric name becomes a column name
            return fail(f"unknown metric {metric!r}; choose from {sorted(METRICS)}")
        if entity_type not in ENTITY_TYPES or window not in ("5m", "1m"):
            return fail("bad entity_type or window")
        W = cfg["windows"]["primary_s"] if window == "5m" else cfg["windows"]["zoom_s"]
        w0, w1 = to_window(cfg, start), to_window(cfg, end)
        scale = cfg["windows"]["primary_s"] // W                    # convert 5m window ids to the chosen grid
        lo = (w0 * scale) if w0 is not None else -1
        hi = ((w1 + 1) * scale - 1) if w1 is not None else 2**62
        f = parquet(cfg, f"window_features_{window}.parquet")
        if window == "5m" and metric in BASELINED:
            sql = (f"SELECT f.window_id, f.{metric} AS value, b.median, b.hod_median, b.upper_band, b.lower_band, b.z_robust "
                   f"FROM read_parquet('{f}') f LEFT JOIN (SELECT * FROM read_parquet('{parquet(cfg, 'baselines_5m.parquet')}') "
                   f"WHERE metric = ? AND entity_type = ? AND entity_id = ?) b USING (window_id) "
                   f"WHERE f.entity_type = ? AND f.entity_id = ? AND f.window_id BETWEEN ? AND ? ORDER BY f.window_id")
            params = [metric, entity_type, entity_id, entity_type, entity_id, lo, hi]
        else:
            sql = (f"SELECT window_id, {metric} AS value FROM read_parquet('{f}') "
                   f"WHERE entity_type = ? AND entity_id = ? AND window_id BETWEEN ? AND ? ORDER BY window_id")
            params = [entity_type, entity_id, lo, hi]
        df = con().execute(sql, params).df()
        if len(df) > max_rows:                                      # keep the most recent rows
            df = df.tail(max_rows)
        df["ts"] = (df["window_id"] * W).astype("int64")
        import pandas as pd
        df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
        return ok({"entity_type": entity_type, "entity_id": entity_id, "metric": metric, "window": window,
                   "proxy_note": _proxy_note(cfg, metric), "rows": [{k: py(v) for k, v in r.items()} for r in df.to_dict("records")]})
    except Exception as e:
        return fail(e)


def _proxy_note(cfg: dict, metric: str) -> str | None:
    for name, p in cfg.get("proxies", {}).items():
        if p.get("metric") == metric:
            return f"{name}: {p['note']}"
    return None
