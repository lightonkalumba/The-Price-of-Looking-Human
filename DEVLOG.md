# DEVLOG — deviations and decisions (times UTC)

- 2026-12-13 22:30 PREREG.md written and tagged `prereg-v1` before any data or experiment.
- 22:35 Push to GitHub refused (403, no GitHub access for the account). Tag prereg-v1 exists locally (commit c9c48c7, 2026-12-13T22:26:22+00:00); will push when access is fixed. Wiki zip not yet available; building simulator meanwhile.
- 22:37 LLM-arm data collection started before the core results because the core is blocked on the wiki zip; the arm is scored only after calibration. Served model reported by the API: deepseek-flash (requested deepseek-chat).
- 23:01 Wiki export downloaded from https://collusion.wiki/explorer/download/full-wiki-logs.zip (zip SHA256SUMS verified, identical to the checksums published on the download page). Edits = revisions.jsonl rows with a label; 899 unlabelled rows and the 3 flagged human handles excluded. Only label and time fields are read.
- Real-data counts differ from the pre-sprint quick probe quoted in the brief (probe: 273 labels >=10 edits, median gap 179 s, 22% <10 s; this export with labelled revisions and human handles excluded: 272 labels, median 61 s, 33% <10 s). Likely a different event definition in the probe; the report uses the numbers printed by scripts/wiki_calibrate.py.
- DEVIATION (before any simulation result was generated with real calibration): machine-step median changed from 4 s to 2 s. Reason: the 4 s floor would erase real fast gaps (real 5% gap quantile = 2.0 s; the floor is applied to the empirical U). 2 s = the real 5% quantile. 4 s kept as a sensitivity run (mach_med=4). Periodicity-test validation above was run with the 4 s value; rerun with 2 s.
- tick_P (scheduled-tick U period) = 61 s = pooled real median gap, as pre-registered.
