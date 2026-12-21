# Matchday AI

Matchday AI forecasts pre-match goals, shots on target, corners, and starting XIs. The same match-history code builds training and forecast features. Match results and lineup observations enter the feature history after their match day.

## Run on Windows

From the repository directory in PowerShell, run:

```powershell
.\run.cmd Setup
.\run.cmd Test
.\run.cmd Train
.\run.cmd Predict --home Arsenal --away Chelsea --league EPL --date 2025-03-16
.\run.cmd Dashboard
```

Setup creates `.venv-matchday` and installs the project dependencies. If Windows has no compatible Python interpreter, setup downloads an official workspace-local CPython build. The same environment runs CLI forecasts, tests, training and the dashboard. [Python on Windows](https://docs.python.org/3.12/using/windows.html#the-nuget-org-packages)

- During development, use `.\run.cmd Train --fast --local-player-data` with a populated player cache. It compares the feature sets with linear count models.
- For an isolated quick experiment, use `.\run.cmd Train --fast --team-only --output-dir data/processed/experiment`. Omit `--output-dir` when you want training to update the forecast used by the CLI and dashboard.
- Use `.\run.cmd Refresh` to update the recent results cache. Refresh before training to include the newer season in the backtest.
- For the optional live odds integration, put the API-Football key in `.env` using `.env.example` and run `.\run.cmd Live`. Training, offline forecasts and the dashboard match form run with local data.

## Run with an existing Python environment

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py
```

Training uses the Football-Data CSVs in `data/raw` and downloads the public player archive into `data/processed`. Use `--local-player-data` with an existing cache or `--team-only` to run without the archive.

Install `requirements-experiments.txt` to run the older PyTorch, XGBoost and LSTM experiments.

## How the backtest works

The backtest uses 2019/20 to 2022/23 for initial training, 2023/24 for model selection, and 2024/25 for the held-out evaluation. The selected model is refit through 2023/24. If cached 2025/26 results are present, the same model is also evaluated on that season. Within each evaluation season, earlier results become available as matches finish.

The outcome benchmark compares independent Poisson, the Dixon–Coles low-score adjustment, direct multinomial prediction, and an equal blend of the last two. It selects the probability model by validation log loss. The main pick is the highest-probability outcome. The separate draw-aware pick uses a threshold that maximizes validation macro F1 while allowing at most one percentage point of validation accuracy loss from the main pick. On the holdouts, the draw-aware rule found more draws and had lower overall accuracy. [Dixon–Coles](https://doi.org/10.1111/1467-9876.00065) · [Goals-based and direct result forecasting](https://www.sciencedirect.com/science/article/pii/S0169207004000676)

The report tracks count MAE, outcome log loss, Brier score, accuracy, class-level precision and recall, draw average precision, and lineup overlap. It shows probability quality and draw-pick results on the same held-out fixtures. The forecast uses one score grid for its match outcome, over/under and both-teams-to-score probabilities.

- Forecast artifact in `models/match_forecast.pkl`
- Detailed backtest in `data/processed/match_backtest.json`

The lineup-aware Poisson run selected the blend on 2023/24. The comparison below holds the count model fixed. The independent Poisson picks selected zero draws in both test seasons.

| Holdout | Matches | 1X2 log loss, independent → blend | Correct draw-aware picks | Draw precision | Draw recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024/25 | 4,823 | 0.9827 → 0.9822 | 417 of 1,441 picks | 28.9% | 34.2% |
| 2025/26 | 4,789 | 0.9915 → 0.9910 | 394 of 1,414 picks | 27.9% | 31.0% |

The blend's highest-probability picks were 52.3% and 51.3% accurate. The draw-aware picks were 49.5% and 47.6% accurate, respectively. The lineup and count forecasts use the same fitted models under either pick rule.

## Benchmark compact pre-match features

The experimental tier compares three feature groups against the existing models on the same fixtures. It selects the best compact candidate by validation 1X2 log loss before scoring the holdouts.

| Group | Inputs |
| --- | --- |
| Compact prior-day | Elo, shrunk scoring and conceding rates, home-venue prior, rest difference, 14-day and 15–21-day match load, recent cup difference, prior-day season points per game, and travel distance |
| Compact with xG | Prior-day inputs plus shrunk xG and non-penalty set-piece xG matchup rates and recent coverage. Team rates borrow from the competition's history available on that date. |
| Compact with projected squad | Adds prior minutes per team match lost to known absences, roster exclusions or transfers, projected-XI co-start frequency, and the gap between starter and substitute log valuations |

Understat coverage is limited to the five leagues and seasons present in the archive. A missing shot map contributes no set-piece observation. Recent team history uses a 12-match, 180-day window, so stale or missing xG falls back to the competition prior and is reflected in the coverage fields. The date-level backtest admits a completed match's events on the following day. The historical release lacks the original publication timestamps for later vendor revisions. [Understat fixture and shot archive via xGTables](https://www.xgtables.io/understat-data/)

The following commands download the historical event files and write the comparison to an isolated artifact:

```powershell
.\.venv-matchday\Scripts\python.exe -m src.event_history
.\run.cmd Train --fast --production --local-player-data --output-dir data/processed/production-benchmark
.\run.cmd Predict --model-path data/processed/production-benchmark/match_forecast.pkl --production-model --home Arsenal --away Chelsea --league EPL --date 2025-03-16
```

Use `--local-player-data` with an existing Transfermarkt cache. Omit it on the first run to download the player archive. The report includes log loss, Brier, ranked probability score and xG coverage comparisons. The normal CLI and dashboard continue to use the primary artifact.

The run linked 10,718 Understat fixtures and found prior xG history for 2,079 of the 4,823 primary holdout fixtures. On that subset, adding xG and set-piece xG to the compact prior-day model lowered independent Poisson 1X2 log loss from 1.0024 to 0.9992. The projected-squad tier had the best validation log loss among the compact candidates.

| Candidate after outcome calibration | 2024/25 1X2 log loss | 2025/26 1X2 log loss | 2024/25 RPS | 2025/26 RPS |
| --- | ---: | ---: | ---: | ---: |
| Existing lineup-aware model | 0.9822 | 0.9910 | 0.1991 | 0.1990 |
| Compact projected-squad model | 0.9938 | 0.9998 | 0.2027 | 0.2017 |

The existing lineup-aware model scored better on both full holdouts, so the compact model is available through the separate benchmark artifact.

| Candidate inputs | Data needed to make them eligible for a future benchmark |
| --- | --- |
| Confirmed XI, formation, referee and late scratches | Fixture-level announcements with a verified publication timestamp and prediction cutoff |
| Goalkeeper post-shot xG saved | Post-shot xG and keeper minutes from the same provider, with prior-match coverage |
| Pressing, flank and aerial matchups | Stable historical event or tracking data and positional assignments available by the forecast cutoff |
| Stakes, new-manager effects and international load | Point-in-time competition rules and standings, dated manager announcements, and player-level international appearances |
| Extreme weather, pitch, altitude and time-zone changes | Archived pre-kickoff forecasts and effective-dated venue attributes |

Results, xG, and cards enter feature history after the match day. The mean forecast excludes same-fixture events, raw finishing residuals, woodwork and deflections. The existing draw calibration is evaluated independently for the compact candidate.

## Repeat a retraining benchmark

```powershell
.\run.cmd Test
.\run.cmd Train --fast --repeat --local-player-data --output-dir data/processed/retrain-repeat
.\run.cmd Predict --model-path data/processed/retrain-repeat/match_forecast.pkl --augmented-model --home Arsenal --away Chelsea --league EPL --date 2025-03-16
```

The repeat run trains the existing feature sets first. It then refits the selected baseline with xG and set-piece history, followed by additional squad features when player history is available. All rounds share the same historical inputs and chronological splits. The report compares calibrated log loss, Brier score, ranked probability score, draw precision and recall, and count errors. The comparison uses 2023/24 for validation. With cached 2026/27 results, it also scores that partial season and records the latest included date.

The augmented candidate is selected by validation log loss and saved alongside the baseline in the experiment artifact. The commands above use the saved experiment in isolation. Run the Understat download command from the compact benchmark section if the xG cache is empty.

| Calibrated 1X2 model | 2024/25 log loss | 2025/26 log loss | 2026/27 log loss through Dec 16 |
| --- | ---: | ---: | ---: |
| Lineup-aware baseline | 0.98217 | 0.99104 | **0.98517** |
| Baseline plus xG | 0.98195 | 0.99085 | 0.98525 |
| Baseline plus xG and squad context | **0.98171** | **0.99055** | 0.98641 |

The repeat run covered 4,823, 4,789, and 2,018 matches in the three test windows. The baseline had the lowest validation log loss, and the augmented models had lower draw-aware recall on the latest sample. These results support keeping the baseline as the primary forecast. The xG-only refit is the best augmented candidate by validation log loss.

## Evaluate all forecast outputs

```powershell
.\run.cmd Test
.\run.cmd Train --repeat --local-player-data --output-dir data/processed/full-evaluation
```

Run this benchmark with the cached results, player history and Understat data. It compares linear and boosted count models, as well as the repeated xG and squad feature refits. The report covers:

- **Home win, draw and away win.** Log loss, Brier, ranked probability score, accuracy, precision and recall, with forecast and observed rates for each class.
- **Home and away goals, shots on target, and corners.** MAE, RMSE, signed forecast bias, and Poisson deviance on fixtures with observed counts. The report identifies the lowest-validation-MAE model separately for each count target.
- **Score probabilities.** Exact-score log loss and calibration scores for over 2.5 goals and both teams to score. The independent and calibrated distributions use the same scoring rules.
- **Projected starting XIs.** Label coverage, starter precision, average correct starters, exact XI matches, and a comparison with repeating the prior XI for each holdout season.

The full report and trained benchmark artifact are saved under `data/processed/full-evaluation`. Models named as best by target are individual comparisons using the validation season.

## Retrain with target-specific blends

```powershell
.\run.cmd Train --repeat --target-ensemble --local-player-data --output-dir data/processed/target-ensemble
.\run.cmd Predict --target-ensemble --model-path data/processed/target-ensemble/match_forecast.pkl --home Arsenal --away Chelsea --league EPL --date 2025-03-16
```

This benchmark adds a Poisson model whose training weights halve every three years. For each of the six count targets, the 2023/24 validation set selects a weighted blend of the baseline and one challenger. The models refit through June 2024 and the report records their weights and results on the same three holdouts. It also evaluates 1X2, exact scores, over 2.5, both teams to score, and projected lineups. The Windows command selects the experimental forecast explicitly.

| Holdout | Fixtures | Count MAE, baseline → ensemble | Calibrated 1X2 log loss, baseline → ensemble |
| --- | ---: | ---: | ---: |
| 2024/25 | 4,823 | 1.5745 → 1.5757 | 0.98217 → 0.98199 |
| 2025/26 | 4,789 | 1.5749 → 1.5753 | 0.99104 → 0.99055 |
| 2026/27 through Dec 16 | 2,018 | 1.6505 → 1.6485 | 0.98517 → 0.98225 |

The ensemble improved calibrated 1X2 log loss in every holdout. On the latest holdout, it lowered MAE for away goals, home shots on target and home corners. Exact-score log loss and Brier scores for over 2.5 and both teams to score rose on that holdout. The recency-weighted candidate earned no weight on validation. The baseline remains the default forecast.

## Forecast a fixture

```bash
python predict.py --home Arsenal --away Chelsea --league EPL --date 2025-03-16
streamlit run dashboard.py
```

An earlier fixture date uses only results and player records from before that day. The model itself has a fixed training cutoff, so use the backtest report for historical performance. Pass `--player-model` to use the best model trained with XI features. The CLI also accepts `--home-available` and `--away-available` followed by Transfermarkt player IDs when the full eligible pool is known. The projected eleven can be partial when recent squad coverage is sparse.

Pass `--availability path/to/availability.csv` to training or the forecast CLI to use verified status records. Provide one row per known player status using the canonical team and league names.

```csv
League,Team,MatchDate,AsOf,PlayerId,Available
EPL,Arsenal,2025-03-16,2025-03-15T16:00:00Z,433177,false
```

Because the historical match tables are processed by day, the CSV uses status records dated before the match day. The model infers the remaining eligible players using recent squads, transfers, past selection and available absence history. Supply dated player status records for confirmed matchday injuries or suspensions. The public lineup archive stops in July 2026, so later fixtures need fresh player inputs for a current XI.

To refresh cached newer results for forecasts, run the following command. Re-run training afterwards if the player archive has been refreshed and needs to be relinked.

```bash
python -m src.data_ingestion --refresh-recent
```

## Test the next improvement

1. Keep `main` as the release branch and `develop` as the integration branch. Start model work from `develop` with `git switch -c model/<short-name> develop`. Use `feature/` or `fix/` for other short-lived branches.
2. Record the baseline and compare changes on validation fixtures using the same dates and feature timestamps. Run `.\run.cmd Test` and compare all available holdouts after choosing the model on validation data.
3. Push the work branch and open a pull request into `develop`. After checks pass, merge it. GitHub automatically deletes eligible head branches after merges. A repository ruleset protects `main` and `develop` from deletion. [GitHub automatic branch deletion](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-the-automatic-deletion-of-branches)
4. To publish a release, start a `release/` branch from `develop` and merge its pull request into `main`. Keep both long-lived branches after every merge. Remove a merged local work branch with `git branch -d <branch-name>` once you have switched to the updated destination branch.

Reusable task prompt

> Test one change to Matchday AI. Preserve pre-match feature timing and the fixed chronological splits. Compare the baseline and candidate by season, including outcome calibration, draw precision and recall, and count MAE. Run the local tests and a forecast through the saved model. Document the commands and results. Commit verified changes without co-author trailers and push to the approved GitHub branch.

## Data

- Match scores and statistics from [Football-Data](https://www.football-data.co.uk/data.php). Recent all-venue and venue form, results, opponent Elo, rest, congestion, season performance, head-to-head, and cached travel distance feed the team models. Missing shot and corner targets are excluded only from the affected regressors.
- [Transfermarkt datasets](https://github.com/dcaribou/transfermarkt-datasets) supplies actual starting XIs, benches, historical appearances and valuations, player ages and transfers. The lineup model learns from actual starters on earlier fixtures and generates predicted XIs as inputs to the match model.
- [Availability Data](https://github.com/withqwerty/availability-data) supplies recorded injuries, suspensions and international absences for six leagues. The model only uses statuses from prior played fixtures.
