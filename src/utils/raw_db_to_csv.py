"""
Export raw.db rows back into the legacy per-league CSV layout that the
preprocessing modules still read from. Use this when you've fixed/updated
raw.db but haven't migrated preprocessing to read from SQLite yet.

    .venv/bin/python -m src.utils.raw_db_to_csv --league ENG_Premier_League ESP_La_Liga
    .venv/bin/python -m src.utils.raw_db_to_csv --league all                # all configured leagues

Writes (overwriting):
    src/data/raw/<LEAGUE>/schedule.csv
    src/data/raw/<LEAGUE>/team_shooting_stats.csv
    src/data/raw/<LEAGUE>/team_passing_stats.csv
    src/data/raw/<LEAGUE>/team_passing_types_stats.csv
    src/data/raw/<LEAGUE>/team_possession_stats.csv
"""
import argparse
import os
import sqlite3
from contextlib import closing

import pandas as pd

from src.utils.raw_db import DB_PATH
from src.utils.csv_to_raw_db import (
    LEAGUE_DISPLAY,
    TEAM_SHOOTING, TEAM_PASSING, TEAM_PASSING_TYPES, TEAM_POSSESSION,
)

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")

SCHEDULE_COLS = [
    "week", "day", "date", "time", "home_team", "home_xg", "score",
    "away_xg", "away_team", "attendance", "venue", "referee",
    "match_report", "notes", "game_id", "league", "season", "game",
]

TEAM_BASE_COLS = ["league", "season", "team", "game", "date", "round", "day",
                  "venue", "result", "GF", "GA", "opponent"]
TEAM_TAIL_COLS = ["time", "match_report"]

STAT_TABLES = {
    "team_shooting":      ("team_shooting_stats.csv",      TEAM_SHOOTING),
    "team_passing":       ("team_passing_stats.csv",       TEAM_PASSING),
    "team_passing_types": ("team_passing_types_stats.csv", TEAM_PASSING_TYPES),
    "team_possession":    ("team_possession_stats.csv",    TEAM_POSSESSION),
}


def _format_score(hs, as_):
    if pd.isna(hs) or pd.isna(as_):
        return ""
    return f"{int(hs)}–{int(as_)}"


def _result(team_score, opp_score):
    if pd.isna(team_score) or pd.isna(opp_score):
        return ""
    if team_score > opp_score:
        return "W"
    if team_score < opp_score:
        return "L"
    return "D"


def _game_label(date, home, away):
    return f"{date} {home}-{away}"


def _season_from_date(date_str):
    """Football season runs Aug → May. Convert ISO date to e.g. '2526'."""
    if not date_str or pd.isna(date_str):
        return None
    y = int(date_str[:4])
    m = int(date_str[5:7])
    yy = (y if m >= 8 else y - 1) % 100
    return f"{yy:02d}{(yy + 1) % 100:02d}"


def export_schedule(conn, league_display, out_path):
    df = pd.read_sql_query(
        "SELECT * FROM matches WHERE league = ? ORDER BY date, time, home_team",
        conn, params=(league_display,),
    )
    out = pd.DataFrame()
    out["week"] = df["week"]
    out["day"] = df["day"]
    out["date"] = df["date"]
    out["time"] = df["time"]
    out["home_team"] = df["home_team"]
    out["home_xg"] = df["home_xg"]
    out["score"] = [_format_score(h, a) for h, a in zip(df["home_score"], df["away_score"])]
    out["away_xg"] = df["away_xg"]
    out["away_team"] = df["away_team"]
    out["attendance"] = df["attendance"]
    out["venue"] = df["venue_name"]
    out["referee"] = df["referee"]
    out["match_report"] = df["match_report"]
    out["notes"] = df["notes"]
    out["game_id"] = df["game_id"]
    out["league"] = df["league"]
    out["season"] = [s if pd.notna(s) and str(s).strip() else _season_from_date(d)
                     for s, d in zip(df["season"], df["date"])]
    out["game"] = [_game_label(d, h, a) for d, h, a in zip(df["date"], df["home_team"], df["away_team"])]
    out = out[SCHEDULE_COLS]
    out.to_csv(out_path, index=False)
    return len(out)


def export_team_stat(conn, league_display, table, csv_filename, col_map, out_path):
    """Join matches + team_<stat> and emit one row per (match, venue) perspective.

    Dedupes on (game_id, venue) — historical data has multiple stat rows per
    (game_id) when team names varied across fetches (e.g. "Newcastle Utd" vs
    "Newcastle United"). The team field is always rebuilt from matches.home_team
    / matches.away_team so the canonical name wins.
    """
    db_to_csv = {db: csv for csv, db in col_map.items()}
    db_cols = list(col_map.values())
    db_cols_sql = ", ".join(f"t.{c}" for c in db_cols)
    q = f"""
        SELECT
            m.game_id, m.league, m.season, m.date, m.round, m.day, m.time,
            m.home_team, m.away_team, m.home_score, m.away_score, m.match_report,
            t.venue, {db_cols_sql}
        FROM {table} t
        JOIN matches m ON m.game_id = t.game_id
        WHERE m.league = ?
        ORDER BY m.date, m.time, m.home_team, t.venue
    """
    df = pd.read_sql_query(q, conn, params=(league_display,))
    if df.empty:
        cols = TEAM_BASE_COLS + list(col_map.keys()) + TEAM_TAIL_COLS
        pd.DataFrame(columns=cols).to_csv(out_path, index=False)
        return 0

    df = df.drop_duplicates(subset=["game_id", "venue"], keep="first")

    home_score = df["home_score"].astype("Int64")
    away_score = df["away_score"].astype("Int64")
    is_home = df["venue"].eq("Home")

    out = pd.DataFrame()
    out["league"] = df["league"]
    out["season"] = [s if pd.notna(s) and str(s).strip() else _season_from_date(d)
                     for s, d in zip(df["season"], df["date"])]
    out["team"] = df["home_team"].where(is_home, df["away_team"])
    out["game"] = [_game_label(d, h, a) for d, h, a in zip(df["date"], df["home_team"], df["away_team"])]
    out["date"] = df["date"]
    out["round"] = df["round"]
    out["day"] = df["day"]
    out["venue"] = df["venue"]
    out["GF"] = home_score.where(is_home, away_score)
    out["GA"] = away_score.where(is_home, home_score)
    out["opponent"] = df["away_team"].where(is_home, df["home_team"])
    out["result"] = [_result(gf, ga) for gf, ga in zip(out["GF"], out["GA"])]
    for db_col in db_cols:
        out[db_to_csv[db_col]] = df[db_col]
    out["time"] = df["time"]
    out["match_report"] = df["match_report"]

    cols = TEAM_BASE_COLS + list(col_map.keys()) + TEAM_TAIL_COLS
    out = out[cols]
    out.to_csv(out_path, index=False)
    return len(out)


def export_league(conn, league_dir):
    league_display = LEAGUE_DISPLAY[league_dir]
    out_dir = os.path.join(RAW_DIR, league_dir)
    os.makedirs(out_dir, exist_ok=True)

    n = export_schedule(conn, league_display, os.path.join(out_dir, "schedule.csv"))
    print(f"  schedule.csv:                 {n}")

    for table, (fname, col_map) in STAT_TABLES.items():
        n = export_team_stat(conn, league_display, table, fname, col_map,
                             os.path.join(out_dir, fname))
        print(f"  {fname:30}: {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", nargs="+", default=["all"],
                    choices=list(LEAGUE_DISPLAY) + ["all"])
    args = ap.parse_args()
    leagues = list(LEAGUE_DISPLAY) if "all" in args.league else args.league

    with closing(sqlite3.connect(DB_PATH)) as conn:
        for league_dir in leagues:
            print(f"\n[{league_dir}]")
            export_league(conn, league_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
