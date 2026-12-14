| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1 | FAIL | lowest F1 AUC at budget ≤1.5×: 0.971 [0.962, 0.980] (budget 1.5×, measured cost 1.08×) |
| H2 | FAIL | min F3 AUC at budget <3×: 0.598 [0.571, 0.628] (budget 2.0×); c*(F3)=2.0, c*(F1)=2.0 (None = not reached ≤10×) |
| H3 | FAIL | unevaded F2 AUC (U vs rest) 0.981 [0.975, 0.985] |
| H4 | PASS | adv-trained stack: n for BA≥0.9 unevaded = 20; vs best ≤2× evasion (cfg [0.0, 1.0, 0.75, 1.0], test cost 1.25×) = never (≤200) |
| H5 | PASS | 0 of 260 testable accounts (272 with at least 10 edits) significant after BH (0.0% of the 272; raw p<0.05: 15 of 260) |
| H6 | FAIL | F1: naive 0.380 → adv-trained 0.780 (Δ +0.400, cfg [0.0, 1.0, 0.75, 1.0]); F3: naive 0.598 → adv-trained 0.766 (Δ +0.168, cfg [0.0, 1.0, 0.25, 1.0]) |
