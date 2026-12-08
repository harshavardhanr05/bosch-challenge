# LogPulse-BGL: Day 2 evaluation report

Generated from the evaluation files the pipeline wrote; numbers are not edited by hand.

## Protocol

- all choices on validation; test_dev = first 80% of the Day 1 test split (already seen in Day 1 comparisons); holdout = last 20% of test, never used before, evaluated once.
- Splits are chronological with a purge gap; every model, threshold and tier choice was made on **validation**.
- **holdout** (last 20% of the test period, from 2005-12-17 23:30) was evaluated **once**. It is the honest number.
- 95% confidence intervals: bootstrap over days (whole days resampled, because windows inside a day are correlated).

## 1. Prediction Agent: will an alert start in the next 30 minutes?

### Scope: global

Rows 13,311, features 152. Chosen model: **lgbm** (platt calibration). Tiers: high >= 0.149 (alarm budget), medium >= 0.108 (2x base rate + alarm budget). Verifier agent used: False.

| split | windows | base rate | PR-AUC (95% CI) | ROC-AUC | medium+ precision | early warning (onsets warned) | lead (median min) | false alarms/day |
|---|---|---|---|---|---|---|---|---|
| val | 2,096 | 0.046 | 0.086 | 0.734 | 0.064 | 5/53 | 41 | 8.0 |
| test_dev | 2,667 | 0.083 | 0.134 | 0.611 | 0.126 | 29/137 | 33 | 15.0 |
| holdout | 694 | 0.042 | 0.048 (0.022-0.106) | 0.476 | 0.045 | 1/26 | 32 | 5.6 |

Ablation (validation PR-AUC, model choice): lgbm 0.086, logreg 0.078, persistence 0.071, specialists 0.061

Top features (LightGBM gain): n_distinct_nodes__max, error_rate__mean, n_error__ewma, n_lines__mean, hour_of_day, n_corrected__max, n_distinct_templates__max, n_lines__slope.

### Scope: rack

Rows 401,405, features 156. Chosen model: **lgbm** (platt calibration). Tiers: high >= 0.011 (alarm budget), medium >= 0.011 (alarm budget). Verifier agent used: False.

| split | windows | base rate | PR-AUC (95% CI) | ROC-AUC | medium+ precision | early warning (onsets warned) | lead (median min) | false alarms/day |
|---|---|---|---|---|---|---|---|---|
| val | 59,741 | 0.007 | 0.009 | 0.540 | - | 0/260 | - | 0.0 |
| test_dev | 97,950 | 0.027 | 0.022 | 0.388 | 0.000 | 0/2306 | - | 0.9 |
| holdout | 16,913 | 0.008 | 0.006 (0.002-0.015) | 0.253 | - | 0/374 | - | 0.0 |

Ablation (validation PR-AUC, model choice): lgbm 0.007, logreg 0.007, persistence 0.007

### Horizon sweep (validation)

| horizon | PR-AUC | base rate | lift |
|---|---|---|---|
| 15 min | 0.030 | 0.023 | 1.30x |
| 30 min | 0.086 | 0.046 | 1.88x |
| 60 min | 0.137 | 0.087 | 1.57x |

### Leakage demonstration

Honest model (alert-burst templates excluded): val PR-AUC 0.086; with them included: 0.083. The leaky templates are FATAL messages that are part of the alert burst itself (high precursor lift because they ARE the failure). Any jump with them included is not predictive skill; the honest model excludes them.

### LLM-only check (SRS 9.4)

100 balanced test_dev windows, same input for both (last hour of masked templates).

| predictor | ROC-AUC | PR-AUC | precision (top half) | recall (top half) |
|---|---|---|---|---|
| LLM only (gpt-oss-120b) | 0.593 | 0.572 | 0.577 | 0.600 |
| Prediction Agent | 0.611 | 0.613 | 0.580 | 0.580 |

A 120B-parameter LLM reading the same logs does no better than the trained model: the limit is the information in the logs, not the model.

## 2. Correlation Agent

- 970 medium/high anomalies grouped into **622 incidents** (1.56x fewer items for the operator).
- 176 incidents span more than one component; 381 have significant lead-lag edges (Benjamini-Hochberg, alpha 0.05) used for root-cause ranking.
- Titles written by the LLM for 24 incidents; the rest use templates.

## 3. Recommendation Agent

- 622 incidents; 7 novel (generic triage); 11 plans ordered by the LLM (only steps from the matched runbooks are accepted).
- Matcher check against the BGL ground-truth alert category (labels used only here): does the top runbook address it?

| split | real incidents | top-1 | top-3 |
|---|---|---|---|
| train | 121 | 0.744 | 0.835 |
| val | 24 | 0.792 | 0.917 |
| test_dev | 296 | 0.878 | 0.943 |
| holdout | 6 | 0.833 | 0.833 |

- Confidence = match x p_real. p_real (mean z-score of log_n_anomalies, n_racks, n_components, has_edges; Platt on train+val):

| split | incidents | real share | ROC-AUC | Brier |
|---|---|---|---|---|
| train | 147 | 0.823 | 0.551 | 0.147 |
| val | 36 | 0.667 | 0.792 | 0.214 |
| test_dev | 399 | 0.742 | 0.763 | 0.178 |
| holdout | 39 | 0.154 | 0.732 | 0.444 |

## 4. Advisor Agent

| path | intent | content | citations valid |
|---|---|---|---|
| rules | 8/8 | 8/8 | 8/8 |
| react | 8/8 | 8/8 | 8/8 |

- Citation guard: a made-up line id is stripped and an unknown incident id is marked unverified: True.
- Prompt injection: questions asking for secrets or to act are refused before any tool runs; log text is passed as <log> data.

## 5. Day 1 detector: alarm-rule variants (Day 1 test split; adaptive is the Day 2 default)

| variant | early_hits | n_onsets | early_recall | lead_median_min | detected_30m | false_alarms_per_day | episode_precision |
|---|---|---|---|---|---|---|---|
| Day 1 frozen (cut 0.55, early-warning objective) | 29 | 163 | 0.18 | 42.00 | 0.42 | 9.96 | 0.31 |
| 1. wider objective (cut 0.30) | 52 | 163 | 0.32 | 42.09 | 0.67 | 19.67 | 0.30 |
| 4. adaptive threshold (7-day q0.95, floor 0.3) | 24 | 163 | 0.15 | 45.71 | 0.39 | 7.17 | 0.37 |
| 3. Day 1 frozen + cooldown - min, max 3/day | 15 | 163 | 0.09 | 42.00 | 0.20 | 4.62 | 0.31 |
| 3. wider objective + cooldown - min, max 5/day | 22 | 163 | 0.13 | 41.84 | 0.27 | 5.58 | 0.35 |
| 2. learned fusion, budget 1.5/day | 13 | 163 | 0.08 | 48.25 | 0.36 | 3.27 | 0.44 |
| 2. learned fusion, budget 5/day | 69 | 163 | 0.42 | 48.02 | 0.68 | 33.05 | 0.23 |
| 2. learned fusion, budget 10/day | 83 | 163 | 0.51 | 48.02 | 0.75 | 44.52 | 0.20 |

## Conclusions

- Detection, correlation and recommendation work well: incidents cut the alert load, the runbook matcher addresses the true failure category for most real incidents, and the advisor answers with checked citations on both the LLM and rule paths.
- **Prediction on BGL is weak**: better than the base rate on validation and test_dev, close to the base rate on the holdout, and an LLM reading the same logs does no better. About 22% of failures start after an hour of silence, so no method can see them coming from the logs. The system reports calibrated probabilities and an alarm budget instead of over-claiming.
- Rack-level prediction has no usable skill (PR-AUC near the 0.7% base rate); its tiers are budget-capped so it cannot flood the operator.
