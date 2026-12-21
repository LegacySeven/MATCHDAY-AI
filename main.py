"""Train a pre-match forecast and backtest it on the 2024/25 season."""

import argparse
import logging
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits
from tabulate import tabulate

from src.config import TARGET_LABELS, TEST_SEASON, TRAIN_SEASONS
from src.data_ingestion import load_all_data, load_recent_matches
from src.event_history import EVENT_DIR, load_cup_calendar, load_event_history
from src.forecast_model import MODEL_PATH, REPORT_PATH, fit_and_backtest, save_forecast
from src.lineup import PlayerArchive, build_player_features
from src.match_history import build_match_features
from src.player_data import ABSENCE_ARCHIVE, ARCHIVE_DIR, fetch_archive
from src.production_features import CORE_COLUMNS, EVENT_COLUMNS, SQUAD_COLUMNS

logger = logging.getLogger(__name__)


def train(args):
    raw = load_all_data(strict=True)
    recent = load_recent_matches(raw)
    next_season_year = (int(TEST_SEASON[:2]) + 1) % 100
    recent_holdout = f"{next_season_year:02d}{(next_season_year + 1) % 100:02d}"
    latest_holdout = f"{(next_season_year + 1) % 100:02d}{(next_season_year + 2) % 100:02d}"
    seasons = [*TRAIN_SEASONS, TEST_SEASON, recent_holdout]
    if args.repeat:
        seasons.append(latest_holdout)
    raw = recent.loc[recent["Season"].isin(seasons) & recent["Date"].lt(pd.Timestamp.today().normalize())]
    production = None
    production_sets = {}
    if args.production or args.repeat:
        events = load_event_history(recent, args.event_data)
        if args.repeat and not events:
            raise ValueError("The repeat benchmark needs linked xG from python -m src.event_history")
        calendar = load_cup_calendar(recent, args.player_data) if args.production else {}
        production = (events, calendar)
    if args.production:
        production_sets["Compact prior-day"] = list(CORE_COLUMNS)
        if events:
            production_sets["Compact with xG"] = list(CORE_COLUMNS + EVENT_COLUMNS)
    matches, _, team_columns = build_match_features(raw, production=production)
    team_columns = [column for column in team_columns if not column.startswith("Pre_")]
    validation_season = TRAIN_SEASONS[-1]
    test = matches["Season"].eq(TEST_SEASON)
    test_cutoff = matches.loc[test, "Date"].min()
    validation = matches["Season"].eq(validation_season) & matches["Date"].lt(test_cutoff)
    validation_cutoff = matches.loc[validation, "Date"].min()
    train = matches["Season"].isin(TRAIN_SEASONS[:-1]) & matches["Date"].lt(validation_cutoff)
    if not train.any() or not validation.any() or not test.any():
        raise ValueError("The expected chronological splits are missing")
    logger.info("Training %d matches, validation %d, test %d", train.sum(), validation.sum(), test.sum())

    player_columns = []
    ranker = None
    lineup_metrics = {}
    archive = None
    if not args.team_only:
        if not args.local_player_data and args.player_data == ARCHIVE_DIR:
            fetch_archive(args.player_data, args.absence_data)
        archive = PlayerArchive(recent, args.player_data, args.availability, args.absence_data)
        player_features, ranker, lineup_metrics = build_player_features(matches, archive, test_cutoff)
        if not lineup_metrics["test_sides_with_actual_xi"] or ranker is None:
            raise ValueError("Player data did not provide training and held-out starting XIs")
        logger.info("Starting XI backtest: %s", lineup_metrics)
        additions = ("MinutesUnavailable", "CoStartRate", "BenchValueGap")
        player_columns = [column for column in player_features if not column.endswith(additions)]
        matches = pd.concat([matches, player_features], axis=1)
        if args.production:
            base = CORE_COLUMNS + (EVENT_COLUMNS if events else ())
            production_sets["Compact with projected squad"] = list(base + SQUAD_COLUMNS)

    later = matches["Season"].eq(recent_holdout) & matches["Date"].gt(matches.loc[test, "Date"].max())
    latest = matches["Season"].eq(latest_holdout) & matches["Date"].gt(matches.loc[test | later, "Date"].max())
    repeat_groups = {}
    if args.repeat:
        repeat_groups["Existing model with xG"] = EVENT_COLUMNS
        if player_columns:
            repeat_groups["Existing model with xG and squad context"] = EVENT_COLUMNS + SQUAD_COLUMNS
    bundle, report = fit_and_backtest(
        matches, train, validation, test, team_columns, player_columns, later,
        fast=args.fast, production_sets=production_sets, repeat_groups=repeat_groups, latest=latest,
        target_ensemble=args.target_ensemble,
    )
    report.update(validation_season=validation_season, test_season=TEST_SEASON, starting_xi=lineup_metrics)
    if later.any():
        report["later_test_season"] = recent_holdout
    if latest.any():
        report["latest_test_season"] = latest_holdout
        report["latest_test_through"] = matches.loc[latest, "Date"].max().date().isoformat()
    report["raw_data"] = {
        "rows": len(raw),
        "leagues": int(raw["League"].nunique()),
        "missing_targets_by_season": {
            season: group[["FTHG", "FTAG", "HST", "AST", "HC", "AC"]].isna().sum().to_dict()
            for season, group in raw.groupby("Season")
        },
    }
    trained_through = matches.loc[train | validation, "Date"].max().date().isoformat()
    report["trained_through"] = trained_through
    bundle.update(ranker=ranker, archive=archive, format_version=2, trained_through=trained_through)
    if production is not None:
        bundle["production_history"] = production
        report["production_coverage"] = {
            "linked_xg_matches": len(events),
            "linked_set_piece_matches": sum(pd.notna(values[2]) for values in events.values()),
            "clubs_with_cup_calendar": len(calendar),
            "xg_history_by_season": {
                season: int(group["Pre_XGCoverage"].gt(0).sum()) for season, group in matches.groupby("Season")
            },
        }
    model_path = args.output_dir / MODEL_PATH.name if args.output_dir else MODEL_PATH
    report_path = args.output_dir / REPORT_PATH.name if args.output_dir else REPORT_PATH
    save_forecast(bundle, report, model_path=model_path, report_path=report_path)
    print(tabulate(
        [(name, row["test"]["mean_mae"], row["test"]["goal_mae"], row["test"]["outcome_log_loss"],
          row["test"]["outcome_accuracy"], row["test"]["outcome_macro_precision"])
         for name, row in report["models"].items()],
        headers=("2024/25 forecast", "Count MAE", "Goal MAE", "1X2 log loss", "1X2 accuracy", "1X2 macro precision"),
        floatfmt=".4f",
    ))
    print(f"Selected on {validation_season}: {bundle['name']}")
    if bundle.get("production_model"):
        print(f"Best compact candidate by validation 1X2 log loss: {bundle['production_model']['name']}")
    if bundle.get("augmented_model"):
        print(f"Best augmented candidate by validation 1X2 log loss: {bundle['augmented_model']['name']}")
    outcome_report = report["outcomes"]
    print(f"Outcome model: {outcome_report['selected_method']}")
    outcome_rows = []
    for split, season in (("test", TEST_SEASON), ("later_test", recent_holdout), ("latest_test", latest_holdout)):
        if split in outcome_report:
            result = outcome_report[split]
            for label in ("independent_poisson", "calibrated_argmax", "calibrated_pick"):
                metrics = result[label]
                outcome_rows.append((
                    season, label.replace("_", " "), metrics["outcome_log_loss"], metrics["outcome_accuracy"],
                    *(metrics["outcome_recall"][outcome] for outcome in ("home", "draw", "away")),
                ))
    print(tabulate(outcome_rows, headers=("Season", "Outcome method", "Log loss", "Accuracy",
                                         "Home recall", "Draw recall", "Away recall"), floatfmt=".4f"))
    print(tabulate(
        [(TARGET_LABELS[target], name) for target, name in report["count_models_by_target"].items()],
        headers=("Count target", "Lowest validation MAE"),
    ))
    if "target_ensemble" in report:
        details = report["target_ensemble"]
        print(tabulate(
            [(TARGET_LABELS[target], ", ".join(f"{name} ({weight:.0%})" for name, weight in weights.items()))
             for target, weights in details["weights_by_target"].items()],
            headers=("Count target", "Validation-selected ensemble weights"),
        ))
    print(f"Model: {model_path}\nReport: {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-only", action="store_true", help="Train without the player archive")
    parser.add_argument("--player-data", type=Path, default=ARCHIVE_DIR, help="Directory containing Transfermarkt CSVs")
    parser.add_argument("--local-player-data", action="store_true", help="Skip downloading player data")
    parser.add_argument("--availability", type=Path, help="Optional dated player availability CSV")
    parser.add_argument("--absence-data", type=Path, default=ABSENCE_ARCHIVE, help="Historical matchday absence ZIP")
    parser.add_argument("--threads", type=int, default=4, help="Native computation threads")
    parser.add_argument("--fast", action="store_true", help="Compare feature sets using linear count models only")
    parser.add_argument("--output-dir", type=Path, help="Save an experiment without replacing the default forecast")
    parser.add_argument("--production", action="store_true", help="Benchmark compact, point-in-time feature sets")
    parser.add_argument("--repeat", action="store_true",
                        help="Refit the baseline with xG and squad feature additions and score one newer holdout")
    parser.add_argument("--target-ensemble", action="store_true",
                        help="Benchmark recency weighting and choose a separate blend for each count target")
    parser.add_argument("--event-data", type=Path, default=EVENT_DIR, help="Cached Understat fixtures and shots")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with threadpool_limits(limits=args.threads):
        train(args)


if __name__ == "__main__":
    main()
