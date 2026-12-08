# Named failure cases for validation (FR-D1-32)

**Selection rule (written before looking at detector output):** the three largest alert bursts (most alert lines) whose onset falls in the validation or test split. Severity uses the validation-frozen cut. A case counts as warned when a medium-or-high anomaly window ENDED within the 60 minutes before the onset.

## CASE-1: MISSED (honest failure case)

- Onset `global-480` at **2005-11-16 03:18:09 UTC** (test split)
- Alert categories: KERNREC, KERNTERM; 4,096 alert lines over 3.1 minutes; racks: R56, R57
- Hour before the onset: 724 lines, 12 corrected errors (memory proxy), 0 timeouts/retries (latency proxy)
- No medium-or-high anomaly ended in the 60 minutes before this onset. The detector missed it; the burst started without a statistical precursor that cleared the frozen cut.
- First alert line (ground truth):
  - `[line 4208381] 2005-11-16 03:18:09 R56-M0-N5-C:J09-U11 KERNEL FATAL: rts: kernel terminated for reason 1004`
- Figure: `reports/figures/case_1.png`

## CASE-2: MISSED (honest failure case)

- Onset `global-436` at **2005-10-28 19:59:30 UTC** (val split)
- Alert categories: KERNREC, KERNTERM; 2,048 alert lines over 0.9 minutes; racks: R62, R63
- Hour before the onset: 860 lines, 0 corrected errors (memory proxy), 0 timeouts/retries (latency proxy)
- No medium-or-high anomaly ended in the 60 minutes before this onset. The detector missed it; the burst started without a statistical precursor that cleared the frozen cut.
- First alert line (ground truth):
  - `[line 3661659] 2005-10-28 19:59:30 R63-M1-N7-C:J09-U11 KERNEL FATAL: rts: kernel terminated for reason 1004`
- Figure: `reports/figures/case_2.png`

## CASE-3: MISSED (honest failure case)

- Onset `global-508` at **2005-11-21 22:46:24 UTC** (test split)
- Alert categories: APPRES, APPSEV, APPTO; 1,856 alert lines over 14.7 minutes; racks: R00, R01, R02, R03, R04, R05
- Hour before the onset: 255 lines, 12 corrected errors (memory proxy), 234 timeouts/retries (latency proxy)
- No medium-or-high anomaly ended in the 60 minutes before this onset. The detector missed it; the burst started without a statistical precursor that cleared the frozen cut.
- First alert line (ground truth):
  - `[line 4258145] 2005-11-21 22:46:24 R77-M1-N8-I:J18-U01 APP FATAL: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:41635, Connection timed out`
- Figure: `reports/figures/case_3.png`


## Demo examples: warned onsets ranked by lead time (SRS 9.5)

32 of 216 validation+test onsets had a qualifying warning. The three with the longest lead time are listed for the demo. They are chosen by lead-time ranking, NOT by the named-case rule above, and the misses above stay in the report.

### DEMO-1: onset 2005-11-22 00:04 UTC (test), APPRES, APPSEV, 192 alert lines
- First warning `rack:R00:3775380` (medium, score 0.77) **64.9 minutes before** the onset; top template: CIO socket read timeout
- Warning evidence:
  - `[line 4259716] 2005-11-21 23:00:31 R00-M0-NC-I:J18-U11 APP FATAL: ciod: Error reading message prefix on CioStream socket to 172.16.96.116:43014, Connection timed out`

### DEMO-2: onset 2005-10-14 13:14 UTC (val), KERNTERM, 7 alert lines
- First warning `rack:R44:3764306` (medium, score 0.77) **64.1 minutes before** the onset; top template: Program Image Load Permission Denied
- Warning evidence:
  - `[line 3588766] 2005-10-14 12:12:22 R44-M1-N8-I:J18-U11 APP FATAL: ciod: Error loading /bgl/apps/followup/RAPTOR/raptor.254.noprint: invalid or missing program image, Permission denied`

### DEMO-3: onset 2005-11-08 20:58 UTC (test), KERNREC, KERNTERM, 1,024 alert lines
- First warning `rack:R63:3771599` (medium, score 0.77) **64.0 minutes before** the onset; top template: Program image too large
- Warning evidence:
  - `[line 4101119] 2005-11-08 19:55:52 R63-M0-N0-I:J18-U11 APP FATAL: ciod: Error loading /p/gb1/bmiller/CALTECH/test/mdcask.opt: program image too big, 1378767600 > 532152320`
