# Milestone 1 study guide: show that you understand the BGL data

Milestone 1 on the slide: **load and explore the dataset, understand the log format and structure, identify key services, events and metrics.**
For each part: what to open, what it shows (real numbers from our run), and the one sentence to say.

---

## Part A. Explore the dataset: "what is this log?"

**Open:** dashboard Home + Explore > Exploration charts; `data/processed/profile.json`; figures `01`, `02`, `03`, `07`, `08`.

| Fact | Number | Where |
| --- | --- | --- |
| What it is | RAS (Reliability, Availability, Serviceability) log of IBM Blue Gene/L at Lawrence Livermore National Lab, from Loghub | README |
| Size | 4,747,963 lines, 709 MB | profile.json |
| Time range | 2005-06-03 to 2006-01-04, 214.7 days | profile.json |
| Hardware | 65 racks, 129 midplanes, 2,561 node cards, 69,251 distinct locations | profile.json |
| Labels | 348,460 lines (7.3%) carry an alert tag; 41 alert categories | fig 06 |
| Gaps | 3,946 of 5,153 hours (77%) have no line at all; the longest is 49 h from 2005-07-31 | fig 08 |
| Bursts | 614 alert bursts covering only 73 h; 1,135 h of alert-free normal operation | fig 07 |

**What to understand and say:**
1. **Volume is extremely bursty.** The median day has ~5,000 lines but the busiest has 392,069 (2005-06-14). The median active 5-minute window has 6 lines; the top 1% hold 40% of all lines. *"A plain volume threshold would alarm all the time, so volume alone is never an anomaly for us."*
2. **Most of the timeline is silence from collection outages, not a healthy system.** *"We treat gaps as missing data, not as quiet: baselines only use active windows."*
3. **Normal and abnormal periods both exist** (slide guideline). *"614 alert bursts are the abnormal periods, the rest is normal; that gives us ground truth to validate against."*
4. **Failures arrive as bursts.** A burst has a median of 4 alert lines over 27 s, but the largest has 152,183 lines over 6.4 h. *"One fault emits thousands of identical lines, so we count failures as onsets, not lines."*

---

## Part B. Log format and structure: "how is a line built?"

**Open:** Explore > Schema & noise; `data/processed/schema.json`; first rows of `data/processed/csv/bgl_structured_labeled.csv`; `reports/keyword_flags.md`.

Read this raw line aloud and point at each field:
```
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
```
| # | Field | Meaning |
| --- | --- | --- |
| 1 | `-` | alert label: `-` = normal, otherwise a category such as `KERNDTLB` (ground truth, kept separate) |
| 2 | `1117838570` | Unix epoch seconds, our master clock |
| 3, 5 | date, microsecond timestamp | redundant with epoch, dropped |
| 4, 6 | `R02-M1-N0-C:J12-U11` | location, written twice: **Rack 02 > Midplane 1 > Node card 0 > card / chip** |
| 7 | `RAS` | type (RAS or NULL) |
| 8 | `KERNEL` | component (our "service") |
| 9 | `INFO` | severity level |
| 10 | free text | the message |

**What to understand and say:**
1. **Format:** unstructured text with 9 fixed fields plus free text. We parse it with one regex; **0 failures**. 316 malformed lines (location `-` with the repeat field missing or garbled) are recovered by a second regex rather than dropped.
2. **The location is a hierarchy** and becomes `rack`, `midplane`, `nodecard`. *"This gives us the topology: Day 2 correlates failures along it."*
3. **Messages become templates.** 358,354 unique messages turn into **398 templates** after masking numbers, hex, IPs and node ids, then Drain3 clustering. Example: `ciod: Error loading <*> invalid or missing program image`. *"The template id is our error code, since BGL has none."*
4. **10 templates cover 72% of all lines; 34 cover 90%.** The log is very repetitive.
5. **Structured output:** `bgl_structured.parquet` and the CSV export, one row per line, with columns line_id, seq, epoch, ts (UTC), node, rack, midplane, nodecard, type, component, level, is_error, event_id, content. Labels sit in a separate file so the detector can never see them.
6. **Noise:** 34,470 empty-message lines (flagged) and 481,429 same-second exact repeats (kept as burst volume).

---

## Part C. Key services, events and metrics: "what matters in it?"

**Open:** Explore > Key events, Trends, Early signals; figures `03`, `05`, `11`; `data/processed/csv/templates.csv`; `reports/findings.md` section 2.

### Services (= components)
| Component | Lines | Error-level share | Role |
| --- | --- | --- | --- |
| KERNEL | 4,324,967 (91%) | 15% | compute-node kernel: memory, cache, interrupts |
| APP | 228,536 | 100% | job / application launch (ciod) |
| DISCOVERY | 97,172 | 43% | hardware discovery |
| MMCS | 88,930 | 100% | control system |
| HARDWARE, MONITOR, LINKCARD, CMCS, BGLMASTER, SERV_NET | ~8,000 together | mixed | service cards, environment monitors, master daemon |

Alert lines come almost entirely from **KERNEL (284,344)** and **APP (63,845)**. Busiest racks: R30 (259k lines, one node card R30-M0-N9 alone 152k), R62, R26.

### The most important insight: severity level is not the same as failure
| Level | Lines | Share that are real alerts |
| --- | --- | --- |
| INFO | 3,735,823 | 0% |
| FATAL | 855,501 | **41%** |
| ERROR / SEVERE / WARNING | 155,000 | **0%** |
| FAILURE | 1,714 | 4% |

*"Over half of FATAL lines are not real alerts, and ERROR lines never are. You cannot detect failures by filtering on level; you need patterns over time. That's why we use baselines and detectors."*

### Key events (the slide's categories, mapped to BGL)
| Slide event | BGL evidence | Count |
| --- | --- | --- |
| errors | ERROR/SEVERE/FATAL/FAILURE lines | 988,783 (20.8%) |
| warnings | WARNING lines | 23,357 |
| restarts | `ciodb has been restarted`, `EndServiceAction is restarting`, `BGLMaster has been started` | 4,283 |
| timeouts | `Ido packet timeout`, `Connection timed out`, `retrying` | 10,059 |
| corrected errors | `ddr errors detected and corrected`, `instruction cache parity error corrected` | 214,011 |
| slow requests | **not present in BGL** (say so) | - |

Top alert categories: KERNDTLB (data TLB error, 152,734), KERNSTOR (data storage interrupt, 63,491), APPSEV (49,651), KERNMNTF (Lustre mount failed, 31,531).

### Metrics (all per 5-minute window, per component and rack)
| Slide metric | Our metric | Proxy? |
| --- | --- | --- |
| log volume | `n_lines` | real |
| error rate | `error_rate` | real |
| response time | `n_retry_timeout` | **proxy** |
| CPU / memory | `n_corrected` (corrected memory and cache errors) | **proxy**: BGL has no CPU or memory counters |
| resource usage | `n_distinct_nodes` | **proxy** |
| novelty | `n_new_templates` | real |

*"BGL has no CPU, memory or latency counters, so we use proxies from event rates and always label them as proxies."*

### Early signals (move into Milestone 2)
Train-only precursor mining: restarts and service actions (`BGLMaster has been started` 3.9x, `LinkCard is not fully functional` 3.7x, `EndServiceAction is restarting` 2.8x) make a failure in the next 30 minutes 3-4 times more likely.

---

## Likely judge questions

- **Why templates?** 358k unique messages are too many to reason about; 398 patterns are reviewable, and the template id gives us an error code.
- **Why not just use the FATAL level?** 59% of FATAL lines are not alerts and ERROR lines never are (table above).
- **What are the labels and do you train on them?** The first field is an expert-assigned alert tag. We use it only to evaluate; it's stored in a separate file the detector never reads.
- **Why are there gaps?** Collection outages; the longest is 49 hours. We don't treat them as quiet periods.
- **Where are CPU and memory?** Not in BGL. Proxies are corrected-error counts and timeouts, named as proxies.
- **What's a "service" here?** The component field (KERNEL, APP, MMCS, ...). The rack > midplane > node card hierarchy plays the dependency topology.

## 5-minute self-test before presenting
1. Read one raw line field by field without notes.
2. Say the size, time span, gap share and alert share from memory.
3. Explain why FATAL is not a good failure label.
4. Name the 4 biggest components, the 4 biggest alert categories and what each means.
5. Map each slide metric to its BGL metric and say which are proxies.
