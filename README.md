# Matchday AI

Matchday AI forecasts pre-match goals, shots on target, corners, and starting XIs. The same match-history code builds training and forecast features. Match results and lineup observations enter the feature history after their match day.

## Train and evaluate

```bash
python -m pip install -r requirements.txt
python main.py
```

Training uses the Football-Data CSVs in `data/raw` and downloads the public player archive into `data/processed`. Use `--local-player-data` with an existing cache or `--team-only` to run without the archive.

The backtest uses 2019/20 to 2022/23 for initial training, 2023/24 for model selection, and 2024/25 for the held-out evaluation. The selected model is refit through 2023/24. If cached 2025/26 results are present, the same model is also evaluated on that season. Within each evaluation season, earlier results become available as matches finish. The report compares the original feature families, extended team features, and extended team features plus predicted XIs using the same fixtures and algorithms. It includes count MAE, 1X2 log loss, Brier score, accuracy and precision, plus lineup precision and overlap with the actual starters.

- Forecast artifact in `models/match_forecast.pkl`
- Detailed backtest in `data/processed/match_backtest.json`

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

## Data

- Match scores and statistics from [Football-Data](https://www.football-data.co.uk/data.php). Recent all-venue and venue form, results, opponent Elo, rest, congestion, season performance, head-to-head, and cached travel distance feed the team models. Missing shot and corner targets are excluded only from the affected regressors.
- [Transfermarkt datasets](https://github.com/dcaribou/transfermarkt-datasets) supplies actual starting XIs, benches, historical appearances and valuations, player ages and transfers. The lineup model learns from actual starters on earlier fixtures and generates predicted XIs as inputs to the match model.
- [Availability Data](https://github.com/withqwerty/availability-data) supplies recorded injuries, suspensions and international absences for six leagues. The model only uses statuses from prior played fixtures.
