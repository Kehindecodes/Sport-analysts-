"""
One-shot backfill: load existing src/data/raw/<LEAGUE>/*.csv into raw.db.

Idempotent — uses ON CONFLICT DO UPDATE, so re-running overwrites.
After this works, fetchers should be updated to write to raw.db directly
(see upsert_matches / upsert_team_stats patterns below).

Usage:
    python -m src.utils.csv_to_raw_db                            # all leagues
    python -m src.utils.csv_to_raw_db --league ENG_Premier_League
"""
import argparse
import os
import re
import sqlite3

import pandas as pd

from src.utils.raw_db import DB_PATH, get_connection, init_schema

LEAGUE_DISPLAY = {
    "ENG_Premier_League": "ENG-Premier League",
    "ESP_La_Liga":        "ESP-La Liga",
    "FRA_Ligue_1":        "FRA-Ligue 1",
    "GER_Bundesliga":     "GER-Bundesliga",
    "ITA_Serie_A":        "ITA-Serie A",
}

RAW_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "raw",
)

GAME_ID_RE = re.compile(r"/en/matches/([a-f0-9]{8})/")


# -------- Parsers -------- #

def parse_game_id(url):
    if pd.isna(url):
        return None
    m = GAME_ID_RE.search(str(url))
    return m.group(1) if m else None


def parse_score(s):
    """'2–0' (en-dash) or '2-0' -> (2, 0). Blank -> (None, None)."""
    if pd.isna(s) or str(s).strip() == "":
        return None, None
    parts = re.split(r"[\u2013\-]", str(s))
    if len(parts) != 2:
        return None, None
    try:
        return int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        return None, None


def normalize_season(s):
    if pd.isna(s) or str(s).strip() == "":
        return None
    try:
        return str(int(float(s)))
    except (ValueError, TypeError):
        return str(s).strip()


def _clean(v):
    return None if pd.isna(v) else v


def _to_int(v):
    """Coerce '16479.0', 16479.0, '16479' -> 16479. NaN/blank -> None."""
    if pd.isna(v) or v == "":
        return None
    try:
        return int(float(v))
    except (ValueError, TypeError):
        return None


# -------- Column maps (CSV -> DB) -------- #

TEAM_SHOOTING = {
    "Standard_Gls": "gls", "Standard_Sh": "sh", "Standard_SoT": "sot",
    "Standard_SoT%": "sot_pct", "Standard_G/Sh": "g_per_sh",
    "Standard_G/SoT": "g_per_sot", "Standard_Dist": "dist",
    "Standard_FK": "fk", "Standard_PK": "pk", "Standard_PKatt": "pk_att",
    "Expected_xG": "xg", "Expected_npxG": "npxg",
    "Expected_npxG/Sh": "npxg_per_sh",
    "Expected_G-xG": "g_minus_xg",
    "Expected_np:G-xG": "np_g_minus_xg",
}

TEAM_PASSING = {
    "Total_Cmp": "total_cmp", "Total_Att": "total_att",
    "Total_Cmp%": "total_cmp_pct", "Total_TotDist": "total_tot_dist",
    "Total_PrgDist": "total_prg_dist",
    "Short_Cmp": "short_cmp", "Short_Att": "short_att", "Short_Cmp%": "short_cmp_pct",
    "Medium_Cmp": "medium_cmp", "Medium_Att": "medium_att", "Medium_Cmp%": "medium_cmp_pct",
    "Long_Cmp": "long_cmp", "Long_Att": "long_att", "Long_Cmp%": "long_cmp_pct",
    "Ast": "ast", "xAG": "xag", "xA": "xa", "KP": "kp",
    "1/3": "final_third", "PPA": "ppa", "CrsPA": "crs_pa", "PrgP": "prg_p",
}

TEAM_PASSING_TYPES = {
    "Att": "att",
    "PassTypes_Live": "live", "PassTypes_Dead": "dead",
    "PassTypes_FK": "fk", "PassTypes_TB": "tb",
    "PassTypes_Sw": "sw", "PassTypes_Crs": "crs",
    "PassTypes_TI": "ti", "PassTypes_CK": "ck",
    "CornerKicks_In": "ck_in", "CornerKicks_Out": "ck_out", "CornerKicks_Str": "ck_str",
    "Outcomes_Cmp": "outcomes_cmp", "Outcomes_Off": "outcomes_off", "Outcomes_Blocks": "outcomes_blocks",
}
# Some older scrapes emitted spaced-out column names; coalesce in.
PASSING_TYPES_FALLBACK = {
    "live": "Pass Types_Live", "dead": "Pass Types_Dead", "fk": "Pass Types_FK",
    "tb": "Pass Types_TB", "sw": "Pass Types_Sw", "crs": "Pass Types_Crs",
    "ti": "Pass Types_TI", "ck": "Pass Types_CK",
    "ck_in": "Corner Kicks_In", "ck_out": "Corner Kicks_Out", "ck_str": "Corner Kicks_Str",
}

TEAM_POSSESSION = {
    "Poss": "poss",
    "Touches_Touches": "touches",
    "Touches_Def Pen": "touches_def_pen", "Touches_Def 3rd": "touches_def_3rd",
    "Touches_Mid 3rd": "touches_mid_3rd", "Touches_Att 3rd": "touches_att_3rd",
    "Touches_Att Pen": "touches_att_pen", "Touches_Live": "touches_live",
    "TakeOns_Att": "take_ons_att", "TakeOns_Succ": "take_ons_succ",
    "TakeOns_Succ%": "take_ons_succ_pct", "TakeOns_Tkld": "take_ons_tkld",
    "TakeOns_Tkld%": "take_ons_tkld_pct",
    "Carries_Carries": "carries", "Carries_TotDist": "carries_tot_dist",
    "Carries_PrgDist": "carries_prg_dist", "Carries_PrgC": "carries_prg_c",
    "Carries_1/3": "carries_final_third", "Carries_CPA": "carries_cpa",
    "Carries_Mis": "carries_mis", "Carries_Dis": "carries_dis",
    "Receiving_Rec": "receiving_rec", "Receiving_PrgR": "receiving_prg_r",
}

PLAYER_SUMMARY = {
    "pos": "pos", "age": "age", "nation": "nation",
    "jersey_number": "jersey_number", "min": "minutes",
    "Performance_Gls": "perf_gls", "Performance_Ast": "perf_ast",
    "Performance_Sh": "perf_sh", "Performance_SoT": "perf_sot",
    "Performance_CrdY": "perf_crd_y", "Performance_CrdR": "perf_crd_r",
    "Performance_Tkl": "perf_tkl", "Performance_Int": "perf_int",
    "Performance_Blocks": "perf_blocks",
    "Performance_PK": "perf_pk", "Performance_PKatt": "perf_pk_att",
    "Performance_Touches": "perf_touches",
    "Passes_Att": "passes_att", "Passes_Cmp": "passes_cmp",
    "Passes_Cmp%": "passes_cmp_pct", "Passes_PrgP": "passes_prg_p",
    "Carries_Carries": "carries", "Carries_PrgC": "carries_prg_c",
    "TakeOns_Att": "take_ons_att", "TakeOns_Succ": "take_ons_succ",
    "Expected_xG": "expected_xg", "Expected_npxG": "expected_npxg",
    "Expected_xAG": "expected_xag",
    "SCA_SCA": "sca", "SCA_GCA": "gca",
}


# -------- Upserters (also reusable from fetchers) -------- #

def upsert_matches(conn, records):
    if not records:
        return 0
    cols = list(records[0].keys())
    placeholders = ", ".join(f":{c}" for c in cols)
    updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "game_id")
    sql = (
        f"INSERT INTO matches ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT(game_id) DO UPDATE SET {updates}"
    )
    conn.executemany(sql, records)
    return len(records)


def upsert_team_stats(conn, table, records):
    if not records:
        return 0
    cols = list(records[0].keys())
    placeholders = ", ".join(f":{c}" for c in cols)
    updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c not in ("game_id", "team"))
    sql = (
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT(game_id, team) DO UPDATE SET {updates}"
    )
    try:
        conn.executemany(sql, records)
        return len(records)
    except sqlite3.IntegrityError:
        # Fall back to one-at-a-time so we can report which row broke.
        ok = 0
        for rec in records:
            try:
                conn.execute(sql, rec)
                ok += 1
            except sqlite3.IntegrityError as e:
                print(f"    SKIP {table} game_id={rec.get('game_id')} team={rec.get('team')} venue={rec.get('venue')!r}: {e}")
        return ok


def upsert_player_summary(conn, records):
    if not records:
        return 0
    cols = list(records[0].keys())
    placeholders = ", ".join(f":{c}" for c in cols)
    updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c not in ("game_id", "player"))
    sql = (
        f"INSERT INTO player_summary ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT(game_id, player) DO UPDATE SET {updates}"
    )
    conn.executemany(sql, records)
    return len(records)


# -------- Loaders -------- #

def load_matches(conn, league_dir):
    path = os.path.join(RAW_ROOT, league_dir, "schedule.csv")
    if not os.path.exists(path):
        return 0
    df = pd.read_csv(path)
    df = df.dropna(subset=["game_id", "home_team", "away_team", "date"])

    records = []
    for _, r in df.iterrows():
        hs, as_ = parse_score(r.get("score"))
        league = r.get("league")
        if pd.isna(league) or not str(league).strip():
            league = LEAGUE_DISPLAY.get(league_dir, league_dir)
        records.append({
            "game_id":      r["game_id"],
            "league":       league,
            "season":       normalize_season(r.get("season")),
            "week":         _to_int(r.get("week")),
            "round":        _clean(r.get("round")) if "round" in df.columns else None,
            "date":         r["date"],
            "time":         _clean(r.get("time")),
            "day":          _clean(r.get("day")),
            "home_team":    r["home_team"],
            "away_team":    r["away_team"],
            "home_score":   hs,
            "away_score":   as_,
            "home_xg":      _clean(r.get("home_xg")),
            "away_xg":      _clean(r.get("away_xg")),
            "attendance":   _to_int(r.get("attendance")),
            "venue_name":   _clean(r.get("venue")),
            "referee":      _clean(r.get("referee")),
            "match_report": _clean(r.get("match_report")),
            "notes":        _clean(r.get("notes")),
        })
    return upsert_matches(conn, records)


def _team_stats_to_records(df, col_map, fallback=None):
    """Shared transform for the four team-perspective stats CSVs."""
    df = df.copy()
    # Filter junk rows (season-aggregate rows with blank team/game).
    df = df.dropna(subset=["team", "match_report"])
    df = df[df["team"].astype(str).str.strip() != ""]
    df["game_id"] = df["match_report"].apply(parse_game_id)
    df = df.dropna(subset=["game_id"])
    df = df.drop_duplicates(subset=["game_id", "team"], keep="last")

    records = []
    for _, r in df.iterrows():
        rec = {"game_id": r["game_id"], "team": r["team"], "venue": r.get("venue")}
        for csv_col, db_col in col_map.items():
            val = r.get(csv_col)
            if (pd.isna(val) or val == "") and fallback and db_col in fallback:
                val = r.get(fallback[db_col])
            rec[db_col] = _clean(val)
        records.append(rec)
    return records


def load_team_stats(conn, league_dir, csv_name, table, col_map, fallback=None):
    path = os.path.join(RAW_ROOT, league_dir, csv_name)
    if not os.path.exists(path):
        return 0
    df = pd.read_csv(path)
    records = _team_stats_to_records(df, col_map, fallback)
    return upsert_team_stats(conn, table, records)


def load_player_summary(conn, league_dir):
    path = os.path.join(RAW_ROOT, league_dir, "player_summary_stats.csv")
    if not os.path.exists(path):
        return 0
    df = pd.read_csv(path)
    df = df.dropna(subset=["player", "team", "game"])

    # player CSV has no game_id column — resolve via matches table.
    match_lookup = pd.read_sql(
        "SELECT game_id, date, home_team, away_team FROM matches", conn
    )
    split = df["game"].str.split(" ", n=1, expand=True)
    df["_date"] = split[0]
    teams = split[1].str.split("-", n=1, expand=True)
    df["_home"], df["_away"] = teams[0], teams[1]
    df = df.merge(
        match_lookup,
        how="left",
        left_on=["_date", "_home", "_away"],
        right_on=["date", "home_team", "away_team"],
    )
    unresolved = df["game_id"].isna().sum()
    if unresolved:
        print(f"    warn: {unresolved} player rows could not resolve game_id (team-name mismatch)")
    df = df.dropna(subset=["game_id"])
    df = df.drop_duplicates(subset=["game_id", "player"], keep="last")

    records = []
    for _, r in df.iterrows():
        rec = {"game_id": r["game_id"], "team": r["team"], "player": r["player"]}
        for csv_col, db_col in PLAYER_SUMMARY.items():
            rec[db_col] = _clean(r.get(csv_col))
        records.append(rec)
    return upsert_player_summary(conn, records)


# -------- Orchestration -------- #

def migrate_league(conn, league_dir):
    print(f"[{league_dir}]")
    print(f"  matches:            {load_matches(conn, league_dir)}")
    print(f"  team_shooting:      {load_team_stats(conn, league_dir, 'team_shooting_stats.csv',       'team_shooting',       TEAM_SHOOTING)}")
    print(f"  team_passing:       {load_team_stats(conn, league_dir, 'team_passing_stats.csv',        'team_passing',        TEAM_PASSING)}")
    print(f"  team_passing_types: {load_team_stats(conn, league_dir, 'team_passing_types_stats.csv',  'team_passing_types',  TEAM_PASSING_TYPES, PASSING_TYPES_FALLBACK)}")
    print(f"  team_possession:    {load_team_stats(conn, league_dir, 'team_possession_stats.csv',     'team_possession',     TEAM_POSSESSION)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=list(LEAGUE_DISPLAY) + ["all"], default="all")
    ap.add_argument("--db", default=DB_PATH)
    args = ap.parse_args()

    init_schema(args.db)
    with get_connection(args.db) as conn:
        leagues = list(LEAGUE_DISPLAY) if args.league == "all" else [args.league]
        for league in leagues:
            migrate_league(conn, league)
    print(f"\nDone. DB: {args.db}")


if __name__ == "__main__":
    main()
