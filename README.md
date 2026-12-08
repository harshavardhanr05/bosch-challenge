# LogPulse-BGL: Predictive Incident Intelligence (Bosch challenge)

Multi-agent log intelligence on the Blue Gene/L (BGL) supercomputer log (4.7 million lines, 215 days, Loghub).
The system parses the log, detects anomalies with evidence, groups them into incidents, estimates the risk of a
failure in the next 30 minutes, recommends runbook actions and answers questions with cited evidence. It is
**recommend-only**: it never executes anything on a real system.

- **Day 1: the system's eyes.** Parsing, templates, proxy metrics, early-warning detection with evidence lines.
- **Day 2: the multi-agent system.** Correlation, prediction, recommendation and advisor agents under a LangGraph supervisor, plus a FastAPI backend, a live replay dashboard and a dynamic parser for unknown logs.
- **Generic adapter.** Any log is parsed with an LLM-written parser, then the LLM proposes context-aware features. Every proposal is checked on the data before it is used.

Design and requirements: `details/LogPulse-BGL SRS and Implementation Guide (Day 1 + Day 2).md`.

---

## Agent architecture

```mermaid
flowchart LR
    subgraph IN["Input"]
        RAW[("BGL.log<br/>or any log file")]
    end

    subgraph D1["Day 1 · ingest + features"]
        ING["Ingest + adapter<br/>(regex, anchored fallback)"]
        DYN["Dynamic parser (optional)<br/>LLM writes the parser spec,<br/>verified on 300 real lines"]
        TPL["Drain3 templates"]
        FEAT["Windows, proxy metrics,<br/>trailing baselines, onsets"]
    end

    subgraph AG["Agents"]
        LA["1 · Log Analysis Agent<br/>4 detectors + fusion,<br/>adaptive threshold, evidence ids"]
        CO["2 · Correlation Agent<br/>incidents, lead-lag graph,<br/>PageRank root cause"]
        PR["3 · Prediction Agent<br/>P(failure in 30 min), global + rack,<br/>LightGBM, calibrated, SHAP, ETA"]
        RE["4 · Recommendation Agent<br/>14 runbooks, Jaccard + TF-IDF,<br/>confidence = match × p_real"]
        AD["5 · Advisor Agent<br/>ReAct, 9 read-only tools,<br/>citation check, refusals"]
    end

    SUP{{"Supervisor<br/>(LangGraph)"}}
    TOOLS[["Read-only tool layer<br/>services/ · typed contracts"]]
    STORE[("Parquet + DuckDB<br/>data/processed")]
    LLM(["Cerebras gpt-oss-120b<br/>cached, capped per run"])

    subgraph OUT["Serving"]
        API["FastAPI :8000"]
        UI["Streamlit dashboard :8501<br/>replay clock"]
    end

    RAW --> ING --> TPL --> FEAT
    RAW -. unknown format .-> DYN --> TPL
    FEAT --> STORE
    SUP --> LA --> CO --> PR --> RE
    LA & CO & PR & RE --> STORE
    STORE --> TOOLS
    TOOLS --> AD
    TOOLS --> API --> UI
    AD --> API
    LLM -. titles .-> CO
    LLM -. plan order .-> RE
    LLM -. reasoning .-> AD
    LLM -. parser spec .-> DYN
```

### Supervisor flow (one run over a time range)

```mermaid
stateDiagram-v2
    [*] --> Detect: time range
    Detect --> Correlate: alarms found
    Detect --> Predict: no alarm
    Correlate --> Predict
    Predict --> Recommend: incidents or high risk
    Predict --> [*]: nothing to act on
    Recommend --> [*]
    note right of Detect: Log Analysis Agent
    note right of Recommend: recommend-only, never executes
```

### Generic adapter (any log)

```mermaid
flowchart LR
    L[("unknown log")] --> P["dynparse<br/>LLM parser spec<br/>(anonymised samples,<br/>≤3 repairs, cached)"]
    P --> S["structured Parquet<br/>+ Drain3 templates"]
    S --> PL["Feature plan<br/>LLM proposes severity map,<br/>entities, session ids,<br/>numbers in messages,<br/>template categories"]
    PL --> V{"verify on data"}
    V -- accepted --> F["features: baseline /<br/>heuristic / LLM plan"]
    V -- rejected --> R["listed in report"]
    F --> DET["detection<br/>IsolationForest, robust z,<br/>novelty, rule signal"]
    F --> PRE["prediction<br/>LightGBM vs logistic"]
    F --> SES["session lifecycle<br/>step timing vs other sessions"]
    DET & PRE & SES --> REP["report.md + page 10"]
```

| Agent | Module | What it does |
|---|---|---|
| Log Analysis | `agents/log_analysis.py` | Day 1 detector (statistical, sequence, Isolation Forest, novelty, then fusion). The Day 2 default alarm rule is the adaptive threshold |
| Correlation | `day2/correlate.py` | Groups anomalies into incidents (shared rack/midplane within 10 min). Builds a timeline and a lead-lag graph (Benjamini-Hochberg corrected), ranks root causes with PageRank, LLM titles |
| Prediction | `day2/predict.py` | P(alert onset in next 30 min), global and per rack. LightGBM, logistic, persistence and specialists compete on validation. Calibrated; risk tiers under an alarm budget; SHAP reasons, Poisson ETA |
| Recommendation | `day2/recommend.py` | 14 team-written runbooks (`kb/runbooks.yaml`), Jaccard + TF-IDF match. The LLM orders the plan but can only use runbook steps. Confidence = match × p_real; novel incidents get generic triage |
| Advisor | `agents/advisor.py` | ReAct (≤6 LLM steps) or a rule path. 9 read-only tools, citation check; refuses requests for secrets or actions |
| Supervisor | `day2/supervisor.py` | LangGraph: detect, correlate, predict, recommend, with early exits. Traces in `data/processed/traces/` |
| Replay | `day2/replay.py` | Shared sim clock for the API and UI (1 h per minute). Nothing after the clock is shown |
| Dynamic parser | `dynparse.py` | LLM writes a parser spec for an unknown log from 40 anonymised samples, verified on 300 real lines (≥99%), then converts the whole file to Parquet/CSV + Drain3 |
| Generic adapter | `generic/plan.py`, `generic/pipeline.py` | LLM feature plan (verified on the data), three feature variants compared, adaptive window, detection, prediction, session timing |

---

## How to run

Requirements: Python 3.11, about 8 GB RAM, the BGL log from [Loghub](https://github.com/logpai/loghub) saved as `data/BGL.log`.

```powershell
# Windows (PowerShell 7)
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env          # optional: set LLM_PROVIDER=cerebras and CEREBRAS_API_KEY=...

.\make.ps1 day1                 # parse, templates, features, detection, evaluation, contract gate, tests
.\make.ps1 day2                 # correlate, predict, recommend, LLM-only check, advisor eval, report, contract gate, tests
.\make.ps1 demo                 # API on http://localhost:8000/docs + dashboard on http://localhost:8501
```

```bash
# Linux / macOS
python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
make day1 && make day2 && make demo
```

```bash
# Docker: pipeline once, then api + ui (BGL.log in ./data, optional .env for the LLM key)
docker compose up --build
```

| Command | What it does |
|---|---|
| `.\make.ps1 ui` | Dashboard only (port 8501) |
| `.\make.ps1 api` | API only (port 8000, Swagger at `/docs`) |
| `.\make.ps1 test` / `validate` | pytest (45 tests) / Day 1 → Day 2 contract gate |
| `python -m logpulse.day2.run --no-llm` | Day 2 with zero API calls (rule and template fallbacks) |
| `python -m logpulse.dynparse data/BGL.log --name bgl` | Dynamic parser on the full file |
| `python -m logpulse.generic.pipeline bgl` | Generic adapter: plan, features, detection, prediction, report |
| `python -m logpulse.generic.pipeline openstack_abnormal --entity-labels data/OpenStack/anomaly_labels.txt` | Same on OpenStack, with VM labels used only for evaluation |
| `streamlit run ui_openstack/app.py --server.port 8502` | Separate OpenStack demo dashboard |

Set `PYTHONPATH=src` when calling modules directly. Every step is idempotent and cached by config hash, so a warm
re-run takes seconds. **The LLM is optional.** Every call is cached on disk by prompt hash and capped per run
(`config/day2.yaml` → `llm`). The whole build made about 45 calls the first time and 0 on re-runs. Only masked
templates and anonymised samples are sent.

**Dashboard pages:** Home · 0 Overview (replay, health, risk gauge, incidents) · Explore · Anomalies · Findings ·
4 Incidents · 5 Predictions · 6 Advisor · 7 Agent Activity · 8 Evaluation · 9 Dynamic Parser · 10 Generic Pipeline.

**API:** `GET /incidents`, `/incidents/{id}`, `/incidents/{id}/graph`, `/incidents/{id}/recommendation`, `/predictions`,
`/predictions/explain`, `/anomalies`, `/metrics`, `/templates/search`, `/eval`, `/health`, `POST /evidence`,
`/advisor/ask`, `/supervisor/run`, `/replay/start|pause|seek`, `GET /replay/status`.

---

## Results

**Evaluation protocol:** splits are chronological with a purge gap, and every model, threshold and tier choice was
made on **validation**. The **holdout** (the last 20% of the test period, from 2005-12-17 23:30) was evaluated
once. Full numbers: [`reports/eval_report.md`](reports/eval_report.md).

### Headline

| Task | Result |
|---|---|
| Parsing | 4,747,963 lines, 0 parse failures; 398 templates |
| **Detection** (window contains failures), generic adapter with LLM plan | **ROC-AUC 0.944**, PR-AUC 0.693 (base 0.089), 0.17 false alarms/day |
| Detection without context (counts only) | ROC-AUC 0.836, PR-AUC 0.418 |
| Correlation | 970 anomalies → **622 incidents** (1.56× less to review); 381 with significant lead-lag edges |
| Recommendation, right runbook ranked first | train 0.74 · val 0.79 · test_dev 0.88 · **holdout 0.83** (top-3: 0.83–0.94) |
| Recommendation confidence (p_real) ROC-AUC | val 0.79 · test_dev 0.76 · holdout 0.73 |
| Advisor scenarios | **8/8** intent, content and valid citations on both the rule and LLM paths |
| OpenStack sessions (generic adapter, LLM plan) | ROC-AUC 0.996 for anomalous VMs; step timing alone 1.0 |
| **Prediction**, 30 min ahead (global) | val ROC 0.734 · test_dev 0.611 · **holdout 0.476** |

### Prediction, honestly

| Split | Windows | Base rate | PR-AUC | ROC-AUC | Onsets warned | False alarms/day |
|---|---|---|---|---|---|---|
| val | 2,096 | 0.046 | 0.086 | 0.734 | 5/53 | 8.0 |
| test_dev | 2,667 | 0.083 | 0.134 | 0.611 | 29/137 | 15.0 |
| holdout | 694 | 0.042 | 0.048 (CI 0.022–0.106) | 0.476 | 1/26 | 5.6 |

- A 120B-parameter LLM reading the same last hour of logs gets ROC 0.593, against 0.611 for the agent. The limit is
  the information in the logs, not the model: about 22% of BGL failures start after an hour of silence.
- **Leakage check:** with the alert-burst templates included, validation PR-AUC is 0.083; without them it is 0.086. So
  the model's skill does not come from leaked labels.
- Rack-level prediction has no usable skill. Its tiers are capped by an alarm budget, so it cannot flood the operator.

### Generic adapter on BGL: does context help? (test split, 900 s windows)

| Feature variant | Detection ROC-AUC | PR-AUC | Failures detected within 3 windows | False alarms/day |
|---|---|---|---|---|
| Baseline (counts only) | 0.836 | 0.418 | 13/120 | 0.07 |
| Heuristic (keywords, no LLM) | 0.915 | 0.529 | 33/120 | 0.48 |
| **LLM plan** | **0.944** | **0.693** | **63/120** | 0.17 |

### Dashboard (port 8501)

Screenshots taken from the running dashboard at the holdout start (replay clock 2005-12-17 23:30 UTC).

**Home: Day 1 result and alarm-rule comparison**
![Home](docs/screenshots/home.png)

**Overview: replay clock, service health, failure risk, active incidents with recommended action**
![Overview](docs/screenshots/overview.png)

**Incidents: correlation, timeline, root-cause candidates, evidence graph, recommended actions**
![Incidents](docs/screenshots/incidents.png)

**Predictions: risk curve with real onsets, SHAP reasons, honest evaluation**
![Predictions](docs/screenshots/predictions.png)

**Anomalies: ranked detections with evidence lines**
![Anomalies](docs/screenshots/anomalies.png)

**Evaluation: all agents in one place**
![Evaluation](docs/screenshots/evaluation.png)

**Generic Pipeline: what the LLM plan decided to measure, and the variant comparison**
![Generic pipeline](docs/screenshots/generic_pipeline.png)

---

## Day 1 pipeline

| Step | Module | Output (data/processed unless noted) | SRS |
| --- | --- | --- | --- |
| ingest | `pipeline/ingest.py` + `adapters/bgl.py` | `bgl_parsed`, `bgl_labels`, `parse_errors` | FR-D1-01, 02, 05 |
| templates | `pipeline/templates.py` | `bgl_structured`, `templates`, `drain3_state.bin`, `reports/keyword_flags.md` | FR-D1-06, 07, 28 |
| export_csv | `pipeline/export_csv.py` | `csv/bgl_structured_labeled.csv`, `csv/templates.csv` | slide: queryable CSV |
| timeline | `pipeline/timeline.py` | `timeline_5m` (gaps explicit, 60/15/25 split + purge) | FR-D1-08 |
| features | `pipeline/features.py` | `window_features_5m/1m`, `template_counts_5m` | FR-D1-09, 10, 28 |
| baselines | `pipeline/baselines.py` | `baselines_5m` (trailing, shifted, hour-of-day on train) | FR-D1-11 |
| onsets | `pipeline/onsets.py` | `onsets`, `reports/onset_gate.md` | FR-D1-14 |
| explore | `pipeline/explore.py` | `profile.json`, `explore/*.parquet`, `reports/figures/01..08` | FR-D1-03, 04, 31 |
| precursors | `pipeline/precursors.py` | `precursors`, `leaky_templates.json`, `event_categories` | FR-D1-13, 30 |
| keyevents | `pipeline/keyevents.py` | `key_events` | FR-D1-12 |
| detect | `pipeline/detect.py`, `evidence.py` | `anomalies` (4 detectors, fusion, caps, evidence ids) | FR-D1-15..20 |
| evaluate, tune | `pipeline/evaluate.py`, `tune.py` | `eval_day1.json`, `eval_day1_tuned.json`, figures 09, 10 | FR-D1-21 |
| findings | `pipeline/findings.py` | `reports/findings.md/json`, `reports/cases.md`, `reports/spikes.md` | FR-D1-23, 24, 32, 33 |

Every step is idempotent: `runs/<config_hash>/manifest.json` records timings, peak RAM and row counts, and a step is
skipped when its outputs exist for the same config hash. `python -m logpulse.validate_contracts` is the Day 1 to Day 2 gate.

**Agents and tools.** Agents call only the read-only tools in `services/` (`get_anomalies`, `get_evidence`,
`query_metrics`, `search_templates`, plus the Day 2 incident, prediction and recommendation tools). They return typed
`contracts.py` models and a step trace. The dashboard and the API call the same tools.

### Day 1 early-warning results

Severity ≥ medium, cut 0.55 chosen on validation. The test split was evaluated twice, before and after the
timeout/retry proxy was added, and the numbers did not change.

| split | onsets | warned | recall @60 min | median lead | false alarms / active day | episode precision |
| --- | --- | --- | --- | --- | --- | --- |
| validation | 53 | 3 | 0.06 | 41 min | 0.66 | 0.58 |
| test | 163 | 29 | 0.18 | 42 min | 9.96 | 0.31 |

The adaptive threshold (now the default) gives 24/163 warned, 46 min median lead and 7.2 false alarms per active
day, with episode precision 0.37. The full comparison of alarm rules is in `reports/eval_report.md` §5.

## Limits

- BGL has no CPU, memory, latency, error-code or resource fields. Proxies are used and named as proxies (`proxies` in `config/bgl.yaml`).
- Labels live only in `bgl_labels.parquet` and are read only for onsets, precursor mining and evaluation.
- 30-minute prediction on BGL is near chance on the holdout. The system reports calibrated probabilities and an alarm budget rather than over-claiming.
- Raw and processed data (`data/`) are not committed. Run the pipeline to regenerate them.

## Data licence and citation

The BGL log comes from Loghub and is for research and academic use. The raw log is not committed (`.gitignore`).
Cite: Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu. *Loghub: A Large Collection of System Log Datasets
for AI-driven Log Analytics.* ISSRE 2023; and Loghub-2.0 (ISSTA 2024).
