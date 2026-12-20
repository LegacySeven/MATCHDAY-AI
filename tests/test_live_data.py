import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src import api_football, api_sync
from live_predictions import _extract_market_odds


class LiveDataTests(unittest.TestCase):
    def test_api_errors_do_not_poison_the_cache(self):
        response = Mock()
        response.json.side_effect = [{"errors": {"quota": "denied"}}, {"response": []}]
        with TemporaryDirectory() as directory:
            with (patch.object(api_football, "CACHE_DIR", directory),
                  patch.object(api_football, "API_KEY", "test-key"),
                  patch.object(api_football.requests, "get", return_value=response) as get):
                path = Path(directory) / "match.json"
                with self.assertRaises(RuntimeError):
                    api_football._cached_get("https://example.test", {}, "match")
                self.assertFalse(path.exists())
                api_football._cached_get("https://example.test", {}, "match")
                self.assertEqual(json.loads(path.read_text()), {"response": []})
                api_football._cached_get("https://example.test", {}, "match")
                self.assertEqual(get.call_count, 2)

    def test_completed_fixtures_use_separate_seasons(self):
        with patch.object(api_football, "_cached_get", return_value={"response": []}) as get:
            api_football.get_completed_fixtures("EPL", "2024-06-29", "2024-07-02")
        self.assertEqual([call.kwargs["params"]["season"] for call in get.call_args_list], [2023, 2024])
        self.assertEqual(get.call_args_list[0].kwargs["params"]["to"], "2024-06-30")

    def test_sync_uses_each_leagues_last_date_within_the_cap(self):
        today = date.today()
        data = pd.DataFrame({
            "League": ["EPL", "Serie A"],
            "Date": pd.to_datetime([today - timedelta(days=1), today - timedelta(days=40)]),
            "HomeTeam": ["Arsenal", "Inter"], "AwayTeam": ["Chelsea", "Roma"],
        })
        with patch.object(api_sync, "LEAGUE_IDS", {"EPL": 39, "Serie A": 135}), patch.object(
            api_sync, "get_completed_fixtures", return_value=[]
        ) as get:
            api_sync.sync_recent_fixtures(data, max_days_back=7)
        self.assertEqual(get.call_args_list[0].args[1], (today - timedelta(days=1)).isoformat())
        self.assertEqual(get.call_args_list[1].args[1], (today - timedelta(days=6)).isoformat())

    def test_malformed_odds_do_not_reach_market_comparison(self):
        def market(away):
            return {"bets": [{"name": "Match Winner", "values": [
                {"value": "Home", "odd": "2.0"}, {"value": "Draw", "odd": "3.1"},
                {"value": "Away", "odd": away},
            ]}]}
        self.assertEqual(
            _extract_market_odds([market("nan"), market(None), market("0"), market("4")],
                                 "Match Winner", ["Home", "Draw", "Away"]),
            [{"Home": 2., "Draw": 3.1, "Away": 4.}],
        )


if __name__ == "__main__":
    unittest.main()
