"""Day 2 step 1: correlate and enrich (FR-D2-01..06, FR-D2-31). Correlation Agent core.

1. Incidents: medium/high anomalies (default alarm rule) join when their windows are <= 2 apart and they share a midplane
   or a rack (SRS: midplane, else rack). Extension, measured on our data: a system-wide (global) anomaly also joins every
   concurrent anomaly, because one BGL event often alarms on many racks at once (with the strict rule half of all
   incidents started within 10 minutes of another one). Locations come from the entity and from its evidence lines.
2. Enrichment: topology path, component roles and team-authored dependencies, named top templates, first/last seen,
   and the explicit "environment / version not present in BGL" note.
3. Timeline per incident: key events in time order, de-duplicated with counts, <= 50 entries, each with a line_id.
4. Lead-lag graph per incident: cross-correlation of n_error between the incident's components and racks over +-12
   windows; edge A -> B when the best lag is positive (A leads), |r| >= 0.4 and the BH-adjusted p < 0.05.
5. Root-cause ranking: earliness, severity, out-degree and PageRank on the reversed lead-lag graph; top 3 with reasons.
6. Optional LLM: a short title and a root-cause sentence for the largest incidents, worded over the COMPUTED candidates.
Writes incidents.parquet and incident_graphs.json. Labels are never read here.
"""
from __future__ import annotations

import json
import time

import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from logpulse.day2.common import LLMBudget, apply_alarm_rule, cfg1, d2cfg, dump_json, out_dir, topology

SEVR = {"low": 0, "medium": 1, "high": 2}


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    if n == 0:
        return p
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    r = np.empty(n)
    r[o] = np.minimum(q, 1.0)
    return r


def lead_lag(series: dict[str, np.ndarray], max_lag: int, min_corr: float, alpha: float) -> list[dict]:
    """Edges A -> B (A leads B by `lag` windows). Pure function, unit-tested with a planted lag."""
    names = [k for k, v in series.items() if np.nanstd(v) > 0]
    cand = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = np.nan_to_num(series[a]), np.nan_to_num(series[b])
            best = None
            for lag in range(-max_lag, max_lag + 1):
                if lag == 0:
                    continue
                xs, ys = (x[:-lag], y[lag:]) if lag > 0 else (x[-lag:], y[:lag])      # lag > 0: x at t vs y at t+lag
                if len(xs) < 6 or np.std(xs) == 0 or np.std(ys) == 0:
                    continue
                r, p = stats.pearsonr(xs, ys)
                if best is None or abs(r) > abs(best[1]):
                    best = (lag, r, p)
            if best and abs(best[1]) >= min_corr:
                src, dst, lag = (a, b, best[0]) if best[0] > 0 else (b, a, -best[0])
                cand.append({"source": src, "target": dst, "lag_windows": int(lag), "corr": float(best[1]), "p": float(best[2])})
    if cand:
        q = bh(np.array([c["p"] for c in cand]))
        for c, qq in zip(cand, q):
            c["q"] = float(qq)
    return [c for c in cand if c.get("q", 1) < alpha]


def _locations(an: pd.DataFrame) -> pd.DataFrame:
    """Racks / midplanes / components per anomaly from the entity itself and its evidence lines."""
    ids = sorted({int(i) for l in an.evidence_line_ids for i in l})
    ev = (pl.scan_parquet(out_dir() / "bgl_structured.parquet").filter(pl.col("line_id").is_in(ids))
          .select("line_id", "rack", "midplane", "component").collect().to_pandas().set_index("line_id"))
    racks, mids, comps = [], [], []
    for r in an.itertuples():
        e = ev.reindex([int(i) for i in r.evidence_line_ids]).dropna(how="all")
        rk = {x for x in e.rack.dropna() if x != "UNKNOWN"}
        md = {x for x in e.midplane.dropna() if x and "UNKNOWN" not in x}
        cp = set(e.component.dropna())
        if r.entity_type == "rack":
            rk.add(r.entity_id)
        if r.entity_type == "component":
            cp.add(r.entity_id)
        racks.append(sorted(rk)); mids.append(sorted(md)); comps.append(sorted(cp))
    return an.assign(racks=racks, midplanes=mids, components=comps)


def group(an: pd.DataFrame, max_gap: int) -> np.ndarray:
    """Union-find over anomalies sorted by window: join when <= max_gap windows apart and sharing a midplane (else rack,
    else component for location-free global anomalies). Returns an incident index per anomaly."""
    parent = list(range(len(an)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    last: dict[str, tuple[int, int]] = {}
    for i, r in enumerate(an.itertuples()):
        loc = [f"mp:{m}" for m in r.midplanes] + [f"rk:{k}" for k in r.racks]                      # shared midplane OR rack
        loc = loc or [f"cp:{c}" for c in r.components]
        is_global = r.entity_type == "global"
        # a system-wide (global) anomaly bridges every concurrent anomaly: it is one event seen on many racks
        look = loc + (["any"] if is_global else ["glob"])
        reg = loc + ["any"] + (["glob"] if is_global else [])
        for k in look:
            if k in last and r.window_id - last[k][0] <= max_gap:
                a, b = find(i), find(last[k][1])
                if a != b:
                    parent[a] = b
        for k in reg:
            last[k] = (r.window_id, i)
    roots = np.array([find(i) for i in range(len(an))])
    _, inc = np.unique(roots, return_inverse=True)
    return inc


def run() -> dict:
    t0 = time.time()
    c1, c2 = cfg1(), d2cfg()["correlate"]
    W = c1["windows"]["primary_s"]
    out = out_dir()
    an = apply_alarm_rule(pd.read_parquet(out / "anomalies.parquet"))
    an = an[an.severity.isin(["medium", "high"])].sort_values(["window_id", "anomaly_id"]).reset_index(drop=True)
    an = _locations(an)
    an["incident_idx"] = group(an, c2["max_gap_windows"])
    names = pd.read_parquet(out / "templates.parquet", columns=["event_id", "name", "is_noise"]).set_index("event_id")
    topo = topology()

    # ---- incident table
    inc = []
    for k, g in an.groupby("incident_idx", sort=True):
        tts = {}
        for s in g.top_templates:
            for t in json.loads(s or "[]"):
                tts[t["event_id"]] = tts.get(t["event_id"], 0) + t["count"]
        top = sorted(tts, key=lambda e: -tts[e])
        racks = sorted({x for l in g.racks for x in l}); mids = sorted({x for l in g.midplanes for x in l})
        comps = sorted({x for l in g.components for x in l})
        inc.append({"incident_idx": int(k), "start_window": int(g.window_id.min()), "end_window": int(g.window_id.max()),
                    "start_ts": pd.Timestamp(g.window_start.min()), "end_ts": pd.Timestamp(g.window_start.max()) + pd.Timedelta(seconds=W),
                    "racks": racks, "midplanes": mids, "components": comps, "anomaly_ids": g.anomaly_id.tolist(),
                    "n_anomalies": len(g), "peak_severity": max(g.severity, key=SEVR.get), "max_score": float(g.score_fused.max()),
                    "n_lines": int(g.n_lines.sum()), "split": g.split.iloc[0],
                    "top_event_ids": top[:5], "top_templates": [str(names.name.get(e, e)) for e in top[:5]],
                    "evidence_line_ids": sorted({int(i) for l in g.evidence_line_ids for i in l})[:20],
                    "topology_path": [" > ".join([m.split("-")[0], m]) for m in mids[:5]] or racks[:5] or comps,
                    "dependencies": {cmp: topo["components"].get(cmp, {}).get("depends_on", []) for cmp in comps},
                    "roles": {cmp: topo["components"].get(cmp, {}).get("role", "") for cmp in comps},
                    "absent_fields": topo["absent_fields"]})
    I = pd.DataFrame(inc)
    I["incident_id"] = [f"INC-{i + 1:04d}" for i in range(len(I))]
    an["incident_id"] = an.incident_idx.map(dict(zip(I.incident_idx, I.incident_id)))

    # ---- timelines: one polars pass over the lines inside any incident (on its racks, or its components when location-free)
    st = pl.scan_parquet(out / "bgl_structured.parquet").select("line_id", "epoch", "node", "rack", "component", "event_id")
    lo, hi = int(I.start_window.min() * W - 900), int((I.end_window.max() + 1) * W)
    lines = st.filter(pl.col("epoch").is_between(lo, hi)).collect().to_pandas()
    lines = lines[~lines.event_id.map(names.is_noise).fillna(False)]
    ep = lines.epoch.to_numpy()
    timelines = []
    for r in I.itertuples():
        a, b = np.searchsorted(ep, r.start_window * W - 900), np.searchsorted(ep, (r.end_window + 1) * W)   # 15 min lead-in
        sub = lines.iloc[a:b]
        sub = sub[sub.rack.isin(r.racks)] if r.racks else sub[sub.component.isin(r.components)]
        if sub.empty:
            timelines.append([]); continue
        g = sub.groupby("event_id").agg(ts=("epoch", "min"), count=("line_id", "size"), line_id=("line_id", "first"), node=("node", "first"))
        g = g.sort_values("count", ascending=False).head(c2["timeline_max"]).sort_values("ts")
        timelines.append([{"ts": pd.Timestamp(int(x.ts), unit="s", tz="UTC").isoformat(), "event_id": int(e), "name": str(names.name.get(e, e)),
                           "node": str(x.node), "count": int(x["count"]), "line_id": int(x.line_id)} for e, x in g.iterrows()])
    I["timeline"] = [json.dumps(t) for t in timelines]

    # ---- lead-lag + root cause per incident
    f = pd.read_parquet(out / "window_features_5m.parquet", columns=["window_id", "entity_type", "entity_id", "n_error"])
    f = f[f.entity_type.isin(["component", "rack"])]
    piv = f.pivot_table(index="window_id", columns=["entity_type", "entity_id"], values="n_error", fill_value=0)
    act = pd.read_parquet(out / "timeline_5m.parquet").query("~is_gap").window_id.sort_values().to_numpy()
    graphs, rcs = {}, []
    L = c2["leadlag_max_lag"]
    for r in I.itertuples():
        g = an[an.incident_id == r.incident_id]
        ents = (g.groupby(["entity_type", "entity_id"]).agg(first=("window_id", "min"), n=("anomaly_id", "size"), peak=("score_fused", "max"))
                .reset_index())
        ents = ents[ents.entity_type.isin(["component", "rack"])]
        # add the racks / components seen in evidence even if they had no own anomaly
        for et, lst in (("rack", r.racks), ("component", r.components)):
            for e in lst:
                if not ((ents.entity_type == et) & (ents.entity_id == e)).any():
                    ents.loc[len(ents)] = [et, e, r.start_window, 0, 0.0]
        ents = ents.sort_values(["n", "peak"], ascending=False).head(c2["leadlag_max_entities"])
        i0, i1 = np.searchsorted(act, r.start_window) - 24, np.searchsorted(act, r.end_window) + 24
        idx = act[max(i0, 0): min(i1, len(act))]
        series = {f"{et}:{e}": piv[(et, e)].reindex(idx, fill_value=0).to_numpy(float) if (et, e) in piv.columns else np.zeros(len(idx))
                  for et, e in zip(ents.entity_type, ents.entity_id)}
        edges = lead_lag(series, L, c2["leadlag_min_corr"], c2["leadlag_alpha"]) if len(series) > 1 else []
        G = nx.DiGraph(); G.add_nodes_from(series)
        G.add_edges_from((e["source"], e["target"], {"weight": abs(e["corr"])}) for e in edges)
        pr = nx.pagerank(G.reverse(), weight="weight") if G.number_of_nodes() else {}
        # score: earliness + severity + out-degree + pagerank (each in [0, 1])
        span = max(r.end_window - r.start_window, 1)
        cands = []
        for e in ents.itertuples():
            node = f"{e.entity_type}:{e.entity_id}"
            early = 1 - (e.first - r.start_window) / span if e.n else 0.0
            outd = G.out_degree(node) / max(len(series) - 1, 1) if node in G else 0
            score = 0.4 * early + 0.3 * float(e.peak) + 0.15 * outd + 0.15 * pr.get(node, 0) * len(series)
            reasons = [f"first anomalous {int((e.first - r.start_window) * W / 60)} min after the incident started" if e.n else "named in evidence only",
                       f"peak anomaly score {e.peak:.2f}", f"leads {G.out_degree(node) if node in G else 0} other entities in the lead-lag graph",
                       f"PageRank on the reversed graph {pr.get(node, 0):.2f}"]
            evid = [int(i) for l in g[(g.entity_type == e.entity_type) & (g.entity_id == e.entity_id)].evidence_line_ids for i in l][:5] \
                or r.evidence_line_ids[:3]
            cands.append({"entity_type": e.entity_type, "entity_id": str(e.entity_id), "score": round(float(score), 3), "reasons": reasons,
                          "evidence_line_ids": evid})
        cands = sorted(cands, key=lambda c: -c["score"])[: c2["top_k_root_causes"]]
        if not cands:                                                      # global-only incident
            cands = [{"entity_type": "global", "entity_id": "all", "score": round(float(r.max_score), 3),
                      "reasons": ["system-wide anomaly without a single dominant rack or component"], "evidence_line_ids": r.evidence_line_ids[:3]}]
        rcs.append(cands)
        graphs[r.incident_id] = {"nodes": list(series), "edges": edges,
                                 "edge_evidence": {f"{e['source']}->{e['target']}": [c for c in cands if f"{c['entity_type']}:{c['entity_id']}" in (e["source"], e["target"])][:1]
                                                   for e in edges}}
    I["root_cause_candidates"] = [json.dumps(c) for c in rcs]
    I["n_edges"] = [len(graphs[i]["edges"]) for i in I.incident_id]

    # ---- optional LLM wording (titles + RCA sentence) for the largest incidents, batched, over the computed candidates only
    llm = LLMBudget()
    I["title"] = [f"{r.peak_severity.upper()}: {r.top_templates[0] if r.top_templates else 'anomaly'} on "
                  f"{', '.join(r.racks[:3]) or ', '.join(r.components[:2]) or 'system'}" for r in I.itertuples()]
    I["rca_narrative"] = [f"Most likely origin: {json.loads(rc)[0]['entity_type']} {json.loads(rc)[0]['entity_id']} "
                          f"({json.loads(rc)[0]['reasons'][0]})." for rc in I.root_cause_candidates]
    I["title_by"] = "template"
    n_llm = d2cfg()["llm"]["incident_titles"]
    pick = I.assign(_s=I.peak_severity.map(SEVR)).sort_values(["_s", "n_anomalies", "max_score"], ascending=False).head(n_llm).index
    for chunk in [pick[i:i + 12] for i in range(0, len(pick), 12)]:
        listing = "\n".join(f"{n + 1}. templates: {'; '.join(I.at[i, 'top_templates'][:3])} | racks: {', '.join(I.at[i, 'racks'][:4]) or '-'} | "
                            f"components: {', '.join(I.at[i, 'components'][:3])} | top root-cause candidate: "
                            f"{json.loads(I.at[i, 'root_cause_candidates'])[0]['entity_type']} {json.loads(I.at[i, 'root_cause_candidates'])[0]['entity_id']}"
                            for n, i in enumerate(chunk))
        d = llm.ask_json("For each numbered Blue Gene/L supercomputer incident write a short title (max 10 words) and one sentence on the most "
                         "likely origin. Use ONLY the given root-cause candidate as the origin; do not invent components, numbers or causes. "
                         'Reply as JSON {"items": [{"i": 1, "title": "...", "rca": "..."}]}.\n<log>\n' + listing + "\n</log>")
        for it in (d or {}).get("items", []) if isinstance(d, dict) else []:
            try:
                i = chunk[int(it["i"]) - 1]
            except Exception:
                continue
            if it.get("title"):
                I.at[i, "title"] = str(it["title"])[:120]; I.at[i, "title_by"] = "llm"
            if it.get("rca"):
                I.at[i, "rca_narrative"] = str(it["rca"])[:300]
    keep = ["incident_id", "start_ts", "end_ts", "start_window", "end_window", "racks", "midplanes", "components", "anomaly_ids", "n_anomalies",
            "peak_severity", "max_score", "n_lines", "split", "top_event_ids", "top_templates", "evidence_line_ids", "topology_path", "timeline",
            "root_cause_candidates", "n_edges", "title", "title_by", "rca_narrative"]
    I2 = I[keep].copy()
    for col in ("dependencies", "roles", "absent_fields"):
        I2[col] = I[col].map(json.dumps)
    I2.to_parquet(out / "incidents.parquet", index=False)
    an[["anomaly_id", "incident_id"]].to_parquet(out / "anomaly_incident.parquet", index=False)
    dump_json(out / "incident_graphs.json", graphs)
    info = {"anomalies_in": len(an), "incidents": len(I), "reduction": round(len(an) / max(len(I), 1), 2),
            "incidents_by_split": I.split.value_counts().to_dict(), "multi_component": int((I.components.map(len) >= 2).sum()),
            "with_edges": int((I.n_edges > 0).sum()), "llm": llm.status(), "seconds": round(time.time() - t0, 1)}
    print(info)
    return info


if __name__ == "__main__":
    run()
