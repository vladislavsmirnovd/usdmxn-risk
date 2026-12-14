# Project constitution

The rules this project is built by. They were written down before the
evaluation period was looked at and they override convenience: if a change
breaks one of them, the change is wrong, not the rule.

## 1. Time is one-directional

1. Every feature on day t uses only information available at the Banxico FIX of day t (around noon, Mexico City).
2. Every forecast made on day t is for day t+1. Forecast tables are indexed by the target date, never by the date the forecast was made.
3. US and macro data dated t are not known at the FIX of day t. They enter with a one-business-day lag. When in doubt, lag.
4. Models are evaluated only walk-forward: refit on the past, predict the future, roll. No random train/test splits for time series.
5. These rules are enforced by tests, not by good intentions: a truncation test for features, a target-shift test, and a test that forecasts for day j do not change when x_j changes.

## 2. The test period is sacred

1. 2010–2014 is for training only. 2015 onward is for evaluation only.
2. Nothing is tuned on 2015+: no hyper-parameter, threshold, window or feature is chosen because it looked better there.
3. Hyper-parameters come from the spec or are fixed a priori and written in `config.yaml`, with the reason next to them.
4. Selection rules (e.g. which VaR model wins, what counts as an "edge") are written in code before the results they decide are seen, and are not changed after.

## 3. Report everything

1. Every model, threshold and variant that was run appears in the tables, including those that failed.
2. The number of combinations tried is stated, and final claims use a multiple-testing correction (Bonferroni).
3. A good-looking result must be explained, not celebrated: decompose it (spot / carry / costs), compare it with a fair null, and try to break it (execution lag, alternative data).
4. "No evidence of an edge" is a valid and valuable result.

## 4. Fair benchmarks

1. Hit rates are tested against a direction-blind strategy with the same long/short mix, not against 50%.
2. Forecasts are compared with Diebold–Mariano (HAC variance, Harvey–Leybourne–Newbold correction), not by eyeballing averages.
3. Strategies include costs and carry by default. A cost grid shows how sensitive the result is.
4. A VaR model that passes only by being very conservative is not a winner: average VaR is reported next to every backtest.

## 5. Every number comes from the pipeline

1. `make all` from a fresh clone, with a Banxico token in `.env`, rebuilds every table, figure and the risk note.
2. Numbers in `report/report.md` are read from `report/tables/`, never typed in. Hand-written text (README, NOTES, HISTORY) is checked against the tables before commit.
3. All assumptions live in `config.yaml`. `random_seed: 42` and deterministic model settings make reruns byte-identical.
4. External data are validated before use: each Banxico series id is checked against the SIE catalogue, and the run stops on a mismatch.

## 6. Hygiene

1. No tokens, raw data or notebook outputs in git. `.env` and `data/raw/` are ignored.
2. Dependencies are pinned in `requirements.txt` (Python 3.11).
3. Missing data are handled by a stated rule (forward-fill ≤ 5 business days) and every dropped or patched day is logged.
4. Plain language: every method is explained in `NOTES.md` so the author can defend it out loud.
