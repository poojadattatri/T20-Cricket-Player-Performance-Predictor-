"""
Parse T20 match JSONs into structured match-level and player-match-level tables.

Cricket rules applied:
- Wides: do NOT count as balls faced by batter or legal balls bowled.
- No-balls: do NOT count as balls faced by batter, but batter runs still count.
- Byes/legbyes: legal delivery, counts as ball faced, no batter runs.
- Bowler wicket credit: bowled, caught, caught and bowled, lbw, stumped, hit wicket.
- No bowler credit: run out, retired hurt, obstructing the field.
- Super overs are excluded.
"""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

BOWLER_CREDITED_DISMISSALS = {
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket",
}


def parse_match_json(filepath: str) -> dict[str, Any] | None:
    """Parse a single match JSON and return structured info, or None if invalid."""
    with open(filepath) as f:
        data = json.load(f)

    info = data.get("info", {})

    match_id = Path(filepath).stem
    dates = info.get("dates", [])
    date = dates[0] if dates else None
    teams = info.get("teams", [])

    outcome = info.get("outcome", {})
    winner = outcome.get("winner")
    if "result" in outcome:
        result_type = outcome["result"]
    elif "by" in outcome:
        by = outcome["by"]
        result_type = "wickets" if "wickets" in by else "runs"
    else:
        result_type = "unknown"

    toss = info.get("toss", {})

    match_info = {
        "match_id": match_id,
        "date": date,
        "season": info.get("season", ""),
        "venue": info.get("venue", ""),
        "team1": teams[0] if len(teams) > 0 else None,
        "team2": teams[1] if len(teams) > 1 else None,
        "toss_winner": toss.get("winner"),
        "toss_decision": toss.get("decision"),
        "winner": winner,
        "result_type": result_type,
        "gender": info.get("gender"),
        "team_type": info.get("team_type"),
        "match_type": info.get("match_type"),
    }

    players_by_team = info.get("players", {})
    registry = info.get("registry", {}).get("people", {})

    player_stats = _extract_player_stats(
        data, match_id, date, players_by_team, registry, teams, toss
    )

    return {"match_info": match_info, "player_stats": player_stats}


def _extract_player_stats(
    data: dict,
    match_id: str,
    date: str,
    players_by_team: dict,
    registry: dict,
    teams: list,
    toss: dict,
) -> list[dict]:
    """Extract per-player per-match stats from ball-by-ball data."""

    # Initialize per-player accumulators
    player_data = {}
    batting_order = {}  # team -> list of batter names in order of appearance

    for team_name, player_names in players_by_team.items():
        opponent = [t for t in teams if t != team_name]
        opponent = opponent[0] if opponent else "Unknown"
        batting_order[team_name] = []

        for player_name in player_names:
            player_id = registry.get(player_name, player_name)
            key = (team_name, player_name)
            player_data[key] = {
                "match_id": match_id,
                "player_id": player_id,
                "player_name": player_name,
                "team": team_name,
                "opponent": opponent,
                "date": date,
                # Batting
                "did_bat": False,
                "runs": 0,
                "balls_faced": 0,
                "fours": 0,
                "sixes": 0,
                "dismissal_kind": None,
                # Bowling
                "did_bowl": False,
                "balls_bowled": 0,
                "runs_conceded": 0,
                "wickets": 0,
                "dot_balls": 0,
                # Toss context
                "toss_won": int(toss.get("winner") == team_name),
                "toss_bat": int(toss.get("decision") == "bat"),
            }

    for innings in data.get("innings", []):
        if innings.get("super_over"):
            continue

        batting_team = innings.get("team")
        if batting_team not in batting_order:
            continue

        for over_data in innings.get("overs", []):
            for delivery in over_data.get("deliveries", []):
                batter_name = delivery.get("batter")
                bowler_name = delivery.get("bowler")
                runs_info = delivery.get("runs", {})
                extras_info = delivery.get("extras", {})

                batter_runs = runs_info.get("batter", 0)
                is_wide = "wides" in extras_info
                is_noball = "noballs" in extras_info
                is_illegal = is_wide or is_noball

                # Determine bowling team
                bowling_team = None
                for tname in players_by_team:
                    if tname != batting_team:
                        bowling_team = tname
                        break

                batter_key = (batting_team, batter_name)
                bowler_key = (bowling_team, bowler_name) if bowling_team else None

                # Track batting order
                if (
                    batter_key in player_data
                    and batter_name not in batting_order[batting_team]
                ):
                    batting_order[batting_team].append(batter_name)

                # Update batter stats
                if batter_key in player_data:
                    pd_batter = player_data[batter_key]
                    pd_batter["did_bat"] = True
                    pd_batter["runs"] += batter_runs

                    if not is_illegal:
                        pd_batter["balls_faced"] += 1

                    if batter_runs == 4:
                        pd_batter["fours"] += 1
                    elif batter_runs == 6:
                        pd_batter["sixes"] += 1

                # Update bowler stats
                if bowler_key and bowler_key in player_data:
                    pd_bowler = player_data[bowler_key]
                    pd_bowler["did_bowl"] = True

                    total_conceded = runs_info.get("total", 0)
                    pd_bowler["runs_conceded"] += total_conceded

                    if not is_illegal:
                        pd_bowler["balls_bowled"] += 1
                        if runs_info.get("total", 0) == 0:
                            pd_bowler["dot_balls"] += 1

                # Wickets
                for wicket in delivery.get("wickets", []):
                    kind = wicket.get("kind", "")
                    player_out = wicket.get("player_out")

                    out_key = (batting_team, player_out)
                    if out_key in player_data:
                        player_data[out_key]["dismissal_kind"] = kind

                    if bowler_key and bowler_key in player_data:
                        if kind in BOWLER_CREDITED_DISMISSALS:
                            player_data[bowler_key]["wickets"] += 1

    # Assign batting positions
    results = []
    for key, stats in player_data.items():
        team_name, player_name = key
        order = batting_order.get(team_name, [])
        if player_name in order:
            stats["batting_position"] = order.index(player_name) + 1
        else:
            stats["batting_position"] = None

        # Derived
        stats["overs_bowled"] = stats["balls_bowled"] / 6.0

        # NaN-ify targets for non-participants
        if not stats["did_bat"]:
            stats["runs"] = np.nan
            stats["balls_faced"] = np.nan
            stats["fours"] = np.nan
            stats["sixes"] = np.nan
            stats["dismissal_kind"] = None
            stats["batting_position"] = None

        if not stats["did_bowl"]:
            stats["wickets"] = np.nan
            stats["balls_bowled"] = np.nan
            stats["overs_bowled"] = np.nan
            stats["runs_conceded"] = np.nan
            stats["dot_balls"] = np.nan

        results.append(stats)

    return results


def is_men_international_t20(filepath: str) -> bool:
    """Check if a JSON file is a men's international T20."""
    with open(filepath) as f:
        data = json.load(f)
    info = data.get("info", {})
    return (
        info.get("gender") == "male"
        and info.get("team_type") == "international"
        and info.get("match_type") == "T20"
    )


def parse_all_matches(
    json_dir: str, men_international_only: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all match JSONs and return (match_info_df, player_match_stats_df)."""
    json_files = sorted(
        [
            os.path.join(json_dir, f)
            for f in os.listdir(json_dir)
            if f.endswith(".json")
        ]
    )

    match_rows = []
    player_rows = []

    for filepath in tqdm(json_files, desc="Parsing matches"):
        if men_international_only:
            try:
                with open(filepath) as f:
                    data = json.load(f)
                info = data.get("info", {})
                if not (
                    info.get("gender") == "male"
                    and info.get("team_type") == "international"
                    and info.get("match_type") == "T20"
                ):
                    continue
            except (json.JSONDecodeError, KeyError):
                continue

        try:
            result = parse_match_json(filepath)
        except Exception:
            continue

        if result is None:
            continue

        match_rows.append(result["match_info"])
        player_rows.extend(result["player_stats"])

    match_df = pd.DataFrame(match_rows)
    match_df["date"] = pd.to_datetime(match_df["date"])
    match_df["season"] = match_df["season"].astype(str)
    match_df = match_df.sort_values("date").reset_index(drop=True)

    player_df = pd.DataFrame(player_rows)
    player_df["date"] = pd.to_datetime(player_df["date"])
    player_df = player_df.sort_values(["date", "match_id", "team"]).reset_index(
        drop=True
    )

    return match_df, player_df


if __name__ == "__main__":
    json_dir = os.path.join(os.path.dirname(__file__), "..", "t20s_json")
    output_dir = os.path.join(os.path.dirname(__file__), "..", "artifacts")
    os.makedirs(output_dir, exist_ok=True)

    match_df, player_df = parse_all_matches(json_dir, men_international_only=True)

    match_df.to_parquet(os.path.join(output_dir, "match_info.parquet"), index=False)
    player_df.to_parquet(
        os.path.join(output_dir, "player_match_stats.parquet"), index=False
    )

    print(f"Matches: {len(match_df)}")
    print(f"Player-match rows: {len(player_df)}")
    print(f"Unique players: {player_df['player_id'].nunique()}")
    print(f"\nDate range: {match_df['date'].min()} to {match_df['date'].max()}")
    print(f"\ndid_bat rate: {player_df['did_bat'].mean():.3f}")
    print(f"did_bowl rate: {player_df['did_bowl'].mean():.3f}")
