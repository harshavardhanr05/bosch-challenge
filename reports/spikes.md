# Normal spikes versus real anomalies (FR-D1-33)

Reason codes: **volume only** (lines spiked but error rate, corrected errors, timeouts/retries and new templates stayed flat), **not persistent** (no signal in either of the previous 2 active windows), **one signal** (only one detector agreed), **hour-of-day guard** (busy, but usual for that hour), **passed** (persistent, at least 2 signals, not volume-only).

| kind | reason | window (UTC) | entity | lines | z lines | z error rate | z corrected (memory proxy) | z timeouts (latency proxy) | signals | severity | top template |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| normal | volume only | 2005-07-10 14:45 | global:all | 12,692 | 657.5 | 0.2 | 0.0 | 0.0 | stat, iforest | low | Core Generation |
| normal | not persistent | 2005-11-10 02:45 | global:all | 10,240 | 6904.1 | 0.0 | -0.7 | 0.0 | stat | low | IAR Register Log |
| normal | one signal | 2005-11-03 22:50 | global:all | 23,852 | 8041.6 | 0.0 | -1.2 | 2.0 | stat | low | IAR Register Log |
| normal | hour-of-day guard | 2005-06-21 19:20 | global:all | 22 | 2.5 | n/a | n/a | n/a | - | not reported | - |
| real anomaly | passed | 2005-12-07 16:05 | rack:R35 | 16 | 16.0 | 0.0 | 0.0 | 0.0 | stat, novelty, seq | high | Invalid CNK program image |
| real anomaly | passed | 2005-12-26 21:05 | rack:R61 | 18 | 18.0 | 0.0 | 0.0 | 0.0 | stat, novelty, seq | high | Core Files Generated |
| real anomaly | passed | 2005-08-03 22:35 | rack:R00 | 8 | 8.0 | 0.0 | 0.0 | 0.0 | stat, novelty, seq | high | Lustre mount failed |

Evidence lines:

- normal / volume only: `[line 1976388] 2005-07-10 14:45:00 R25-M0-NF-C:J17-U01 KERNEL INFO: generating core.8360`
- normal / not persistent: `[line 4156826] 2005-11-10 02:46:02 R63-M0-N3-C:J09-U11 KERNEL INFO: iar 00113880 dear 0fee9d0c`
- normal / one signal: `[line 3729034] 2005-11-03 22:50:00 R65-M1-N7-C:J16-U11 KERNEL INFO: iar 00106210 dear 0244c20c`
- normal / hour-of-day guard: z against the rolling median alone would be 6.4, but this hour of day is usually this busy (hour-of-day median 14), so the z used is 2.5
- real anomaly / passed: `[line 4649422] 2005-12-07 16:08:54 R35-M1-N0-I:J18-U11 APP FATAL: ciod: Error loading /p/gb1/light3/sppm_chkpt/sppm: not a CNK program image`
- real anomaly / passed: `[line 4708023] 2005-12-26 21:06:33 R61-M0-N8-I:J18-U11 KERNEL INFO: ciod: generated 64 core files for program /g/g12/rfisher/FLASH3/object/flash3`
- real anomaly / passed: `[line 2935894] 2005-08-03 22:35:34 R00-M0-NC-I:J18-U11 KERNEL FATAL: Lustre mount FAILED : bglio11 : block_id : location`