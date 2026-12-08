# LogPulse-BGL: Day 1 findings

Generated from data by `python -m logpulse.run findings` (config `42a807009abd`), no LLM needed. Every finding cites a real line id from `bgl_structured.parquet`.

## 1. How we explored the logs

- **4,747,963 lines** parsed with 0 failures, 2005-06-03 22:42 to 2006-01-04 16:00 UTC (214.72 days).
- 65 racks, 129 midplanes, 2,561 node cards, 69,251 distinct locations.
- 398 message templates mined with Drain3 from 358,354 unique messages (masking of node ids, hex, IPs, numbers first).
- 348,460 alert-labelled lines (7.3%); labels are kept out of every feature and detector.
- Normal vs abnormal operation: 1,134.8 h alert-free, 72.9 h inside 614 alert bursts, 3,945.6 h of collection gaps.
- Exploration pack: `reports/figures/01..08_*.png` and daily trends `11_trends.png`, `data/processed/profile.json`; queryable CSV: `data/processed/csv/bgl_structured_labeled.csv`.

### Proxy mapping (BGL has no CPU, memory, latency, error code or resource fields)

| slide concept | BGL proxy | note |
| --- | --- | --- |
| memory cache pressure | `n_corrected` | proxy: corrected memory/cache error count |
| response time slow requests | `n_retry_timeout` | proxy: timeout and retry message count |
| error spike | `error_rate` | share of lines at ERROR/SEVERE/FATAL/FAILURE level |
| resource spread | `n_distinct_nodes` | proxy: number of distinct hardware locations logging |
| error code | `event_id` | proxy: the mined template id plays the role of the error code |
| resource | `node` | proxy: the hardware location (rack/midplane/node card) is the resource |
| cpu | `None` | not present in BGL; nearest proxies are error_rate and n_corrected |

### Log format and schema

Raw format: plain text, one record per line, 10 space-separated fields (the 10th is free text).

| # | raw field | format | becomes |
| --- | --- | --- | --- |
| 1 | label | - or alert category | ground truth; split off into bgl_labels.parquet (evaluation only) |
| 2 | epoch | Unix seconds | master clock -> epoch, ts (UTC) |
| 3 | date | yyyy.mm.dd | redundant with epoch, dropped |
| 4 | node | hardware location | node; split into rack, midplane, nodecard (the 'resource' proxy) |
| 5 | timestamp | yyyy-mm-dd-hh.mm.ss.micro | redundant with epoch, dropped |
| 6 | node (repeat) | same as node | dropped |
| 7 | type | RAS or NULL | type |
| 8 | component | KERNEL, APP, MMCS, ... | component (the 'service' role) |
| 9 | level | INFO ... FATAL, FAILURE | level, is_error |
| 10 | content | free text | content; masked + Drain3 -> event_id (the 'error code' proxy) |

Structured columns (`bgl_structured.parquet`): `line_id` (Int64), `seq` (Int64), `epoch` (Int64), `ts` (Datetime(time_unit='us', time_zone='UTC')), `node` (String), `rack` (String), `midplane` (String), `nodecard` (String), `type` (String), `component` (String), `level` (String), `is_error` (Boolean), `event_id` (Int32), `content` (String).

### Noise

- 34,470 lines have an empty message; they are flagged `is_noise` and kept out of key events, precursor mining and first-rank evidence.
- 481,429 lines repeat another line exactly within the same second (same location, component, level, message). They stay in the counts: a single fault legitimately emits thousands of identical lines, which is itself the burst signal.
- All lines are kept so row counts reconcile with the raw file (DR-Q2).

## 2. Key patterns

1. **Logging is bursty: a few windows carry most of the volume.** The busiest 1% of active 5-minute windows hold 40% of all 4,747,963 lines. The median active window has 6 lines, the busiest 42,272. Plain volume thresholds would alarm constantly, so LogPulse caps volume-only spikes at low severity.
2. **A handful of templates dominate.** 398 templates were mined from 4,747,963 lines; the top 5 cover 59% of all lines: 'Core Generation' (1,706,751); 'IAR Register Log' (442,966); 'Floating Point Alignment Exceptions' (257,317); 'Correctable Error Symbol' (201,206); 'Double-Hummer Alignment Exceptions' (175,184).
   Evidence: `[line 2734] 2005-06-03 22:51:25 R20-M1-N5-C:J17-U01 KERNEL INFO: generating core.304`
3. **Most of the timeline is collection gaps, not quiet operation.** Of 5,153.3 hours covered, 3,945.6 hours have no line at all (outages of the log feed), 72.9 hours are inside 614 alert bursts (abnormal periods) and 1,134.8 hours are alert-free normal operation. Baselines and persistence are computed over active windows only.
4. **KERNEL is the dominant 'service'.** KERNEL writes 91% of all lines. BGL has no microservices; the component plays the service role and the rack > midplane > node card hierarchy plays the dependency topology.
5. **Alerts are concentrated in a few categories and arrive in bursts.** 348,460 lines (7.3%) carry an alert label. The top three categories are KERNDTLB (152,734), KERNSTOR (63,491), APPSEV (49,651). They form only 614 bursts (onsets), so one fault produces thousands of lines.
6. **Corrected errors are a constant background (memory/cache pressure proxy).** 'Instruction Cache Parity Corrected' alone has 105,924 lines. Corrected ECC/parity errors are the BGL proxy for memory pressure; their rise against the rolling baseline (n_corrected z-score) is one of the four statistical signals.
   Evidence: `[line 0] 2005-06-03 22:42:50 R02-M1-N0-C:J12-U11 KERNEL INFO: instruction cache parity error corrected`

### Important events by slide category (FR-D1-30)

| category | metric | lines | share of lines | lift of an onset within 30 min (train) | note |
| --- | --- | --- | --- | --- | --- |
| errors | n_error | 988,783 | 20.83% | 1.45 | lines at ERROR, SEVERE, FATAL or FAILURE level |
| warnings | n_warning | 23,357 | 0.49% | 1.36 | lines at WARNING level |
| restarts | n_restart | 4,283 | 0.09% | 1.70 | restart / shutdown / start-up messages (keyword rule) |
| timeouts and retries | n_retry_timeout | 10,059 | 0.21% | 0.65 | proxy for response time: timeout and retry messages |
| corrected errors | n_corrected | 214,011 | 4.51% | 0.94 | proxy for memory/cache pressure: corrected ECC/parity errors |
| slow requests | nan | - | - | n/a | not present in BGL (no request latency field) |

### Top 10 key events (ranked by error share, spike against train baseline and precursor lift)

| event_id | name | category | lines | error share | spike ratio | lift 30m |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | Program Image Load Missing | error | 46,416 | 100% | 1187.9 | 2.15 |
| 17 | Login Failure Missing File | error | 43,647 | 100% | 934.3 | 1.28 |
| 265 | Program Image Load Permission Denied | error | 43,040 | 100% | 1253.0 | 0.57 |
| 183 | LinkCard power module inaccessible | error | 319 | 100% | 78.6 | 3.12 |
| 119 | Node card status report | error | 16,897 | 100% | 128.2 | 1.71 |
| 185 | LinkCard not fully functional | error | 248 | 100% | 62.6 | 3.66 |
| 118 | Missing node card assembly info | error | 17,305 | 100% | 125.6 | 1.71 |
| 235 | Service card init IOException | timeout/retry | 197 | 100% | 84.2 | 1.66 |
| 145 | iDo initialization communication error | timeout/retry | 518 | 100% | 257.4 | 0.50 |
| 157 | Job kill timeout | timeout/retry | 306 | 100% | 21.1 | 0.55 |

## 3. Early signals that indicate risk

**Precursor templates** (train split only, Fisher test with Benjamini-Hochberg q < 0.05, lift = how much more likely an onset is in the next 30 minutes):

| event_id | template | lift | windows | q value |
| --- | --- | --- | --- | --- |
| 237 | BGLMaster started | 3.9x | 25 | 5.9e-03 |
| 185 | LinkCard not fully functional | 3.7x | 23 | 1.6e-02 |
| 233 | Controlling BG/L rows | 3.3x | 22 | 3.4e-02 |
| 183 | LinkCard power module inaccessible | 3.1x | 27 | 2.7e-02 |
| 116 | EndServiceAction performed | 2.9x | 127 | 1.7e-06 |
| 15 | CIODB Restarted | 2.9x | 37 | 1.9e-02 |
| 16 | MMCS DB server started | 2.9x | 33 | 2.7e-02 |
| 115 | EndServiceAction restarting component | 2.8x | 134 | 3.3e-06 |
| 14 | IDOPROXYDB Started | 2.6x | 41 | 2.7e-02 |
| 11 | Program Image Load Missing | 2.1x | 84 | 2.2e-02 |

**Early-warning evaluation** (severity >= medium, medium cut 0.55 frozen on validation with a budget of 1.0 false alarm per active day; test evaluated with the frozen cut, see limits for test re-use):

| split | onsets | warned | recall @60 min | median lead (min) | false alarms / active day | episode precision |
| --- | --- | --- | --- | --- | --- | --- |
| validation | 53 | 3 | 0.06 | 41.3 | 0.66 | 0.58 |
| test | 163 | 29 | 0.18 | 42.0 | 9.96 | 0.31 |

Ablation (each detector alone vs the fused rule, same cut) is in `data/processed/eval_day1_tuned.json`. Reading it honestly: the statistical and sequence detectors alone reach higher recall but at tens of false alarms per day; the persistence and two-signal rules trade recall for a usable alarm rate. The validation false-alarm budget did not hold on the noisier test period.

## 4. Top 10 anomalies with evidence

| # | window (UTC) | entity | severity | score | signals | top templates (count vs usual per window) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2005-08-03 22:35 | rack:R00 | high | 0.885 | statistical spike, never-seen template, unusual event sequence | Lustre mount failed 8 vs 0.01 |
| 2 | 2005-11-18 19:10 | rack:R04 | high | 0.885 | statistical spike, never-seen template, unusual event sequence | Missing program image file 16 vs 0.00 |
| 3 | 2005-11-21 14:40 | rack:R26 | high | 0.885 | statistical spike, never-seen template, unusual event sequence | Machine check with registers 1522 vs 0.00 |
| 4 | 2005-11-29 18:00 | rack:R63 | high | 0.885 | statistical spike, never-seen template, unusual event sequence | CIOD X coordinate out of range 16 vs 0.00; CIOD Node Map File Missing 16 vs 0.00 |
| 5 | 2005-12-07 16:05 | rack:R35 | high | 0.885 | statistical spike, never-seen template, unusual event sequence | Invalid CNK program image 16 vs 0.00 |
| 6 | 2005-12-26 21:05 | rack:R61 | high | 0.885 | statistical spike, never-seen template, unusual event sequence | Core Files Generated 16 vs 0.06; CIOD Incomplete Core File 2 vs 0.00 |
| 7 | 2005-11-07 22:35 | component:MONITOR | high | 0.85 | statistical spike, never-seen template | Link card temperature over limit 8 vs 0.00; Link PGOOD error 4 vs 0.00 |
| 8 | 2005-11-11 19:05 | component:MONITOR | high | 0.85 | statistical spike, never-seen template | Link card temperature over limit 64 vs 0.00; Link PGOOD error 64 vs 0.00 |
| 9 | 2005-06-08 11:45 | global:all | high | 0.83 | statistical spike, unusual template mix, never-seen template | Correctable Error Symbol 43 vs 13.30; Capture error address 6 vs 0.01 |
| 10 | 2005-07-01 18:00 | component:HARDWARE | medium | 0.775 | statistical spike, unusual template mix, never-seen template | EndServiceAction restarting component 50 vs 0.05; EndServiceAction performed 14 vs 0.02 |

1. `[line 2935894] 2005-08-03 22:35:34 R00-M0-NC-I:J18-U11 KERNEL FATAL: Lustre mount FAILED : bglio11 : block_id : location`
2. `[line 4226935] 2005-11-18 19:13:12 R04-M0-N0-I:J18-U11 APP FATAL: ciod: Error loading -mode VN: invalid or missing program image, No such file or directory`
3. `[line 4239034] 2005-11-21 14:40:44 R26-M0-N0-I:J18-U11 KERNEL INFO: MACHINE CHECK PLB write IRQ (mc=1b08x iar 0x00000000 lr 0xc00f837c)`
4. `[line 4304907] 2005-11-29 18:03:21 R63-M0-N0-I:J18-U11 KERNEL INFO: ciod: X coordinate 511 exceeds physical dimension 8 at line 2 of node map file my_map.txt`
5. `[line 4649422] 2005-12-07 16:08:54 R35-M1-N0-I:J18-U11 APP FATAL: ciod: Error loading /p/gb1/light3/sppm_chkpt/sppm: not a CNK program image`
6. `[line 4708023] 2005-12-26 21:06:33 R61-M0-N8-I:J18-U11 KERNEL INFO: ciod: generated 64 core files for program /g/g12/rfisher/FLASH3/object/flash3`
7. `[line 4057125] 2005-11-07 22:38:43 R10-M0-L3 MONITOR FAILURE: Temperature Over Limit on link card`
8. `[line 4189615] 2005-11-11 19:07:44 R77-M0-L0 MONITOR FAILURE: Temperature Over Limit on link card`
9. `[line 190236] 2005-06-08 11:48:42 R34-M1-N3-C:J11-U01 KERNEL INFO: CE sym 8, at 0x05eed3a0, mask 0x01`
10. `[line 1289765] 2005-07-01 18:00:43 UNKNOWN_LOCATION HARDWARE WARNING: EndServiceAction is restarting the NodeCards in midplane R26-M0 as part of Service Action 253`

### Affected components and racks (medium or high anomalies)

| entity | anomalies | high | first seen | last seen | max score | most frequent top template | splits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rack:R55 | 97 | 0 | 2005-10-21 11:55 | 2006-01-03 18:50 | 0.77 | Torus receiver pipe error corrected | test, val |
| rack:R06 | 63 | 0 | 2005-10-15 15:55 | 2006-01-04 05:25 | 0.77 | Torus receiver pipe error corrected | test, val |
| component:KERNEL | 54 | 1 | 2005-06-07 12:30 | 2005-12-26 21:05 | 0.83 | Correctable Error Symbol | test, train, val |
| rack:R10 | 33 | 0 | 2005-11-21 20:20 | 2006-01-03 15:10 | 0.77 | DDR error corrected | test |
| rack:R63 | 28 | 1 | 2005-10-28 20:00 | 2006-01-01 15:05 | 0.88 | Link card temperature over limit | test, val |
| rack:R35 | 27 | 1 | 2005-07-08 23:45 | 2005-12-09 06:20 | 0.88 | CIOStream Socket Read Error | test, train, val |
| rack:R61 | 24 | 1 | 2005-11-18 13:25 | 2006-01-01 15:05 | 0.88 | DDR error corrected | test |
| rack:R30 | 22 | 0 | 2005-07-09 12:30 | 2005-12-11 22:45 | 0.77 | CIOStream Socket Read Error | test, train |
| rack:R07 | 17 | 0 | 2005-11-21 19:05 | 2006-01-02 23:35 | 0.77 | CIOStream Socket Read Error | test |
| rack:R12 | 15 | 0 | 2005-11-21 23:00 | 2005-12-15 07:15 | 0.77 | DDR error corrected | test |
| rack:R14 | 15 | 0 | 2005-11-21 22:45 | 2005-12-15 05:55 | 0.77 | CIOStream Socket Read Error | test |
| rack:R26 | 14 | 1 | 2005-06-14 17:20 | 2005-11-27 04:35 | 0.88 | Signal Received Details | test, train |
| rack:R01 | 14 | 0 | 2005-11-21 23:00 | 2005-12-15 01:30 | 0.77 | DDR error corrected | test |
| rack:R02 | 14 | 0 | 2005-06-22 16:05 | 2005-12-10 05:55 | 0.77 | Signal Received Details | test, train |
| rack:R17 | 13 | 0 | 2005-11-18 14:20 | 2005-12-15 01:30 | 0.77 | DDR error corrected | test |

## 5. Named validation cases and spike evidence

- `reports/cases.md`: CASE-1 MISSED (honest failure case); CASE-2 MISSED (honest failure case); CASE-3 MISSED (honest failure case); DEMO-1 WARNED (demo, lead-time ranked) (65 min lead); DEMO-2 WARNED (demo, lead-time ranked) (64 min lead); DEMO-3 WARNED (demo, lead-time ranked) (64 min lead)
- `reports/spikes.md`: three normal spikes that stayed low and three real anomalies, each with its reason code.

## 6. Day 2 handoff

- bgl_structured.parquet (parse once; event_id per line)
- templates.parquet with names and keyword flags
- window_features_5m/1m.parquet for global, component, rack, midplane
- template_counts_5m.parquet (top-200 + other)
- baselines_5m.parquet (no look-ahead)
- anomalies.parquet with evidence_line_ids (operating severity = validation-frozen cut)
- onsets.parquet (ground truth; global scope is the headline)
- leaky_templates.json (174 templates Day 2 must exclude)
- precursors.parquet (train-only lift, p and BH q values)
- services/: get_anomalies, get_evidence, query_metrics, search_templates
- agents/log_analysis.py: LogAnalysisAgent.run(state) for the Day 2 supervisor

## 7. Limits, stated plainly

- BGL has no CPU, memory, latency, error code or resource fields: proxy metrics are used and named as proxies.
- Labels are used only for evaluation, onsets and precursor mining; no feature or detector reads them.
- Thresholds were chosen on validation only. The detector was changed once after the first test evaluation (the timeout/retry response-time proxy was added to the statistical detector to cover a slide requirement) and the cut was re-chosen on validation, so the test split has been used twice.
- Test has 163 onsets and validation 53: every rate is reported with its count.
- 77% of 5-minute steps are collection gaps; baselines and persistence run over active windows only.