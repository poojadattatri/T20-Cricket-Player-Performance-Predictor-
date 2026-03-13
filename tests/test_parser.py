"""Unit tests for cricket-correct parsing."""

import json
import os
import tempfile

import numpy as np
import pytest

from data.parser import BOWLER_CREDITED_DISMISSALS, parse_match_json


def _make_delivery(batter, bowler, batter_runs, extras=None, wickets=None):
    d = {
        "batter": batter,
        "bowler": bowler,
        "non_striker": "NonStriker",
        "runs": {
            "batter": batter_runs,
            "extras": sum((extras or {}).values()),
            "total": batter_runs + sum((extras or {}).values()),
        },
    }
    if extras:
        d["extras"] = extras
    if wickets:
        d["wickets"] = wickets
    return d


def _make_match(deliveries_inn1, deliveries_inn2=None, super_over_deliveries=None):
    """Build a minimal valid match JSON dict."""
    match = {
        "info": {
            "dates": ["2024-01-15"],
            "gender": "male",
            "match_type": "T20",
            "team_type": "international",
            "teams": ["TeamA", "TeamB"],
            "season": "2024",
            "venue": "Test Ground",
            "toss": {"winner": "TeamA", "decision": "bat"},
            "outcome": {"winner": "TeamA", "by": {"runs": 10}},
            "players": {
                "TeamA": ["Bat1", "Bat2", "Bat3", "AllRound1"]
                + [f"BowlA{i}" for i in range(7)],
                "TeamB": ["BatB1", "BatB2", "BatB3", "AllRoundB1"]
                + [f"BowlB{i}" for i in range(7)],
            },
            "registry": {
                "people": {
                    "Bat1": "p1",
                    "Bat2": "p2",
                    "Bat3": "p3",
                    "AllRound1": "p4",
                    "BatB1": "p5",
                    "BatB2": "p6",
                    "BatB3": "p7",
                    "AllRoundB1": "p8",
                    **{f"BowlA{i}": f"pa{i}" for i in range(7)},
                    **{f"BowlB{i}": f"pb{i}" for i in range(7)},
                }
            },
        },
        "innings": [],
    }

    if deliveries_inn1:
        match["innings"].append(
            {"team": "TeamA", "overs": [{"over": 0, "deliveries": deliveries_inn1}]}
        )

    if deliveries_inn2:
        match["innings"].append(
            {"team": "TeamB", "overs": [{"over": 0, "deliveries": deliveries_inn2}]}
        )

    if super_over_deliveries:
        match["innings"].append(
            {
                "team": "TeamA",
                "super_over": True,
                "overs": [{"over": 0, "deliveries": super_over_deliveries}],
            }
        )

    return match


def _write_and_parse(match_dict):
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as f:
        json.dump(match_dict, f)
        path = f.name
    try:
        result = parse_match_json(path)
    finally:
        os.unlink(path)
    return result


def _find_player(player_stats, name):
    return next(p for p in player_stats if p["player_name"] == name)


class TestWidesAndNoBalls:
    def test_wide_does_not_count_as_ball_faced(self):
        deliveries = [
            _make_delivery("Bat1", "BowlB0", 0, extras={"wides": 1}),
            _make_delivery("Bat1", "BowlB0", 4),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bat1 = _find_player(result["player_stats"], "Bat1")
        assert bat1["balls_faced"] == 1  # only the non-wide counts
        assert bat1["runs"] == 4

    def test_wide_does_not_count_as_legal_ball_bowled(self):
        deliveries = [
            _make_delivery("Bat1", "BowlB0", 0, extras={"wides": 1}),
            _make_delivery("Bat1", "BowlB0", 0),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["balls_bowled"] == 1

    def test_noball_does_not_count_as_ball_faced_but_runs_count(self):
        deliveries = [
            _make_delivery("Bat1", "BowlB0", 4, extras={"noballs": 1}),
            _make_delivery("Bat1", "BowlB0", 2),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bat1 = _find_player(result["player_stats"], "Bat1")
        assert bat1["balls_faced"] == 1
        assert bat1["runs"] == 6  # 4 off no-ball + 2 off legal

    def test_noball_does_not_count_as_legal_ball_bowled(self):
        deliveries = [
            _make_delivery("Bat1", "BowlB0", 2, extras={"noballs": 1}),
            _make_delivery("Bat1", "BowlB0", 0),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["balls_bowled"] == 1


class TestWicketAttribution:
    def test_bowled_credits_bowler(self):
        deliveries = [
            _make_delivery(
                "Bat1",
                "BowlB0",
                0,
                wickets=[{"player_out": "Bat1", "kind": "bowled"}],
            ),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["wickets"] == 1

    def test_caught_credits_bowler(self):
        deliveries = [
            _make_delivery(
                "Bat1",
                "BowlB0",
                0,
                wickets=[
                    {
                        "player_out": "Bat1",
                        "kind": "caught",
                        "fielders": [{"name": "BatB1"}],
                    }
                ],
            ),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["wickets"] == 1

    def test_run_out_does_not_credit_bowler(self):
        deliveries = [
            _make_delivery(
                "Bat1",
                "BowlB0",
                1,
                wickets=[{"player_out": "Bat2", "kind": "run out"}],
            ),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["wickets"] == 0

    def test_retired_hurt_does_not_credit_bowler(self):
        deliveries = [
            _make_delivery(
                "Bat1",
                "BowlB0",
                0,
                wickets=[{"player_out": "Bat1", "kind": "retired hurt"}],
            ),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["wickets"] == 0

    def test_lbw_credits_bowler(self):
        deliveries = [
            _make_delivery(
                "Bat1",
                "BowlB0",
                0,
                wickets=[{"player_out": "Bat1", "kind": "lbw"}],
            ),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["wickets"] == 1

    def test_stumped_credits_bowler(self):
        deliveries = [
            _make_delivery(
                "Bat1",
                "BowlB0",
                0,
                wickets=[{"player_out": "Bat1", "kind": "stumped"}],
            ),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["wickets"] == 1


class TestDNBLabeling:
    def test_player_who_did_not_bat_has_nan_stats(self):
        deliveries = [
            _make_delivery("Bat1", "BowlB0", 10),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bat3 = _find_player(result["player_stats"], "Bat3")
        assert bat3["did_bat"] is False
        assert np.isnan(bat3["runs"])
        assert np.isnan(bat3["balls_faced"])

    def test_player_who_batted_for_zero_has_zero_not_nan(self):
        deliveries = [
            _make_delivery(
                "Bat1",
                "BowlB0",
                0,
                wickets=[{"player_out": "Bat1", "kind": "bowled"}],
            ),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bat1 = _find_player(result["player_stats"], "Bat1")
        assert bat1["did_bat"] is True
        assert bat1["runs"] == 0
        assert bat1["balls_faced"] == 1

    def test_player_who_did_not_bowl_has_nan_bowling_stats(self):
        deliveries = [
            _make_delivery("Bat1", "BowlB0", 4),
        ]
        result = _write_and_parse(_make_match(deliveries))
        # BowlB1 did not bowl
        bowlb1 = _find_player(result["player_stats"], "BowlB1")
        assert bowlb1["did_bowl"] is False
        assert np.isnan(bowlb1["wickets"])
        assert np.isnan(bowlb1["balls_bowled"])


class TestSuperOverExclusion:
    def test_super_over_stats_not_counted(self):
        regular = [_make_delivery("Bat1", "BowlB0", 6)]
        super_over = [_make_delivery("Bat1", "BowlB0", 6)]
        result = _write_and_parse(_make_match(regular, super_over_deliveries=super_over))
        bat1 = _find_player(result["player_stats"], "Bat1")
        assert bat1["runs"] == 6  # only regular innings


class TestBattingPosition:
    def test_batting_position_based_on_order_of_appearance(self):
        deliveries = [
            _make_delivery("Bat1", "BowlB0", 4),
            _make_delivery("Bat2", "BowlB0", 2),
            _make_delivery("Bat3", "BowlB0", 1),
        ]
        result = _write_and_parse(_make_match(deliveries))
        assert _find_player(result["player_stats"], "Bat1")["batting_position"] == 1
        assert _find_player(result["player_stats"], "Bat2")["batting_position"] == 2
        assert _find_player(result["player_stats"], "Bat3")["batting_position"] == 3

    def test_dnb_player_has_no_batting_position(self):
        deliveries = [_make_delivery("Bat1", "BowlB0", 10)]
        result = _write_and_parse(_make_match(deliveries))
        allround = _find_player(result["player_stats"], "AllRound1")
        assert allround["batting_position"] is None


class TestDotBalls:
    def test_dot_ball_counted_on_zero_total(self):
        deliveries = [
            _make_delivery("Bat1", "BowlB0", 0),
            _make_delivery("Bat1", "BowlB0", 0),
            _make_delivery("Bat1", "BowlB0", 4),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["dot_balls"] == 2

    def test_wide_is_not_dot_ball(self):
        deliveries = [
            _make_delivery("Bat1", "BowlB0", 0, extras={"wides": 1}),
            _make_delivery("Bat1", "BowlB0", 0),
        ]
        result = _write_and_parse(_make_match(deliveries))
        bowler = _find_player(result["player_stats"], "BowlB0")
        assert bowler["dot_balls"] == 1
