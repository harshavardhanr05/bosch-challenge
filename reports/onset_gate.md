# Onset density gate (FR-D1-14)

Onset = first alert line after at least 30 minutes without an alert line in its scope.

- Days covered: 214.7
- Global onsets: 614 (2.86 per day)
- Rack onsets: 8229 (38.32 per day)
- Gate (global <= 20 per day): **PASS, headline scope stays global**
- Configured headline scope: `global`
- Days with at least one global onset: 189, max onsets in one day: 10

| scope | split | onsets |
| --- | --- | --- |
| global | test | 163 |
| global | train | 398 |
| global | val | 53 |
| rack | test | 2680 |
| rack | train | 5289 |
| rack | val | 260 |

Report the number of test onsets next to every percentage: with few onsets one hit moves recall a lot (SRS 9.5).