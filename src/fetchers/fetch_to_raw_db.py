"""
DB-direct fbref fetcher — writes straight into src/data/raw.db.

Supersedes fetch_all_data_robust.py + update_all_curl.py for team-level data.
Re-runs heal broken data via upsert on natural keys (game_id for matches;
(game_id, team) for team stats), so there's no append/dedup logic to get wrong.

Run from repo root with the scraper venv:

    .venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db
    .venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league ITA_Serie_A
    .venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --season 2526
    .venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --stat passing
    .venv_scraper/bin/python -m src.fetchers.fetch_to_raw_db --league FRA_Ligue_1 --season 2122
"""
import argparse
import logging
import re
import time

import pandas as pd

_SCORE_RE = re.compile(r"^\s*\d+\s*[\u2013\-]\s*\d+\s*$")


def _looks_like_score(v):
    return v is not None and not pd.isna(v) and bool(_SCORE_RE.match(str(v)))

# Monkey-patch soccerdata's _parse_table before anything else imports it.
def _patched_parse_table(html_table):
    from lxml import etree as lxml_etree
    from lxml import html as _html

    for elem in html_table.xpath(".//span[contains(@class, 'f-i')]"):
        parent = elem.getparent()
        if parent is not None:
            lxml_etree.strip_elements(parent, "span", with_tail=False)
    for elem in html_table.xpath(".//tbody/tr[contains(@class, 'spacer')]"):
        parent = elem.getparent()
        if parent is not None:
            parent.remove(elem)
    for elem in html_table.xpath(".//tbody/tr[contains(@class, 'thead')]"):
        parent = elem.getparent()
        if parent is not None:
            parent.remove(elem)
    try:
        # fbref's cached HTML lacks a charset declaration, so lxml decodes it
        # as latin-1 and mangles UTF-8 chars (e.g. "–" becomes "â\x80\x93").
        # Round-trip via latin-1 bytes → utf-8 recovers the original string.
        html_str = _html.tostring(html_table, encoding="unicode")
        try:
            html_str = html_str.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
        from io import StringIO
        (df_table,) = pd.read_html(StringIO(html_str), flavor="lxml")
        return df_table.convert_dtypes()
    except Exception:
        return pd.DataFrame()


import soccerdata.fbref as _fbref_mod  # noqa: E402
_fbref_mod._parse_table = _patched_parse_table

from .improved_selenium_fbref import ImprovedSeleniumFBref  # noqa: E402

from src.utils.raw_db import get_connection, init_schema  # noqa: E402
from src.utils.csv_to_raw_db import (  # noqa: E402
    upsert_matches,
    upsert_team_stats,
    parse_game_id,
    parse_score,
    normalize_season,
    _clean,
    _to_int,
    TEAM_SHOOTING,
    TEAM_PASSING,
    TEAM_PASSING_TYPES,
    TEAM_POSSESSION,
    PASSING_TYPES_FALLBACK,
    LEAGUE_DISPLAY,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SEASONS = ["2122", "2223", "2324", "2425", "2526"]

# stat_type -> (db table, csv->db col map, optional fallback map)
STAT_TABLES = {
    "shooting":      ("team_shooting",      TEAM_SHOOTING,      None),
    "passing":       ("team_passing",       TEAM_PASSING,       None),
    "passing_types": ("team_passing_types", TEAM_PASSING_TYPES, PASSING_TYPES_FALLBACK),
    "possession":    ("team_possession",    TEAM_POSSESSION,    None),
}


def _flatten(df):
    """Collapse MultiIndex columns produced by soccerdata into flat strings."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            "_".join(str(c).strip() for c in tup if c and str(c) != "nan").strip("_")
            for tup in df.columns.values
        ]
    return df


def fetch_matches(conn, fbref, league_dir):
    df = fbref.read_schedule()
    if df.empty:
        log.warning("  schedule: empty")
        return 0
    df = _flatten(df.reset_index())

    default_league = LEAGUE_DISPLAY.get(league_dir, league_dir)
    records = []
    for _, r in df.iterrows():
        gid = r.get("game_id")
        if (
            pd.isna(gid)
            or pd.isna(r.get("home_team"))
            or pd.isna(r.get("away_team"))
            or pd.isna(r.get("date"))
        ):
            continue
        # fbref drops xG columns for the current season, which shifts the score
        # value into home_xg and attendance into away_xg. Detect and unshift.
        score_raw = r.get("score")
        home_xg_raw = r.get("home_xg")
        away_xg_raw = r.get("away_xg")
        if (pd.isna(score_raw) or str(score_raw).strip() == "") and _looks_like_score(home_xg_raw):
            score_raw = home_xg_raw
            attendance_raw = away_xg_raw
            home_xg_raw = None
            away_xg_raw = None
        else:
            attendance_raw = r.get("attendance")

        hs, as_ = parse_score(score_raw)
        league = r.get("league")
        if pd.isna(league) or not str(league).strip():
            league = default_league
        records.append({
            "game_id":      gid,
            "league":       league,
            "season":       normalize_season(r.get("season")),
            "week":         _to_int(r.get("week")),
            "round":        _clean(r.get("round")),
            "date":         str(r["date"])[:10],
            "time":         _clean(r.get("time")),
            "day":          _clean(r.get("day")),
            "home_team":    r["home_team"],
            "away_team":    r["away_team"],
            "home_score":   hs,
            "away_score":   as_,
            "home_xg":      _clean(home_xg_raw),
            "away_xg":      _clean(away_xg_raw),
            "attendance":   _to_int(attendance_raw),
            "venue_name":   _clean(r.get("venue")),
            "referee":      _clean(r.get("referee")),
            "match_report": _clean(r.get("match_report")),
            "notes":        _clean(r.get("notes")),
        })
    return upsert_matches(conn, records)


def fetch_team_stat(conn, fbref, stat_type):
    df = fbref.read_team_match_stats(stat_type=stat_type)
    if df.empty:
        return 0
    df = _flatten(df.reset_index())
    df = df.dropna(subset=["team", "match_report"])
    df = df[df["team"].astype(str).str.strip() != ""]
    df["game_id"] = df["match_report"].apply(parse_game_id)
    df = df.dropna(subset=["game_id"])
    df = df.drop_duplicates(subset=["game_id", "team"], keep="last")

    table, col_map, fallback = STAT_TABLES[stat_type]
    records = []
    for _, r in df.iterrows():
        rec = {"game_id": r["game_id"], "team": r["team"], "venue": r.get("venue")}
        for csv_col, db_col in col_map.items():
            val = r.get(csv_col)
            if (pd.isna(val) or val == "") and fallback and db_col in fallback:
                val = r.get(fallback[db_col])
            rec[db_col] = _clean(val)
        records.append(rec)
    return upsert_team_stats(conn, table, records)


def process(conn, league_dir, season, stat_types, skip_schedule):
    league_name = LEAGUE_DISPLAY[league_dir]
    log.info(f"[{league_dir} / {season}]")
    fbref = ImprovedSeleniumFBref(
        leagues=[league_name],
        seasons=[season],
        no_cache=True,
        headless=False,
    )
    try:
        if not skip_schedule:
            try:
                n = fetch_matches(conn, fbref, league_dir)
                log.info(f"  matches:            {n}")
            except Exception as e:
                log.error(f"  schedule FAILED: {e}")

        for stat in stat_types:
            try:
                n = fetch_team_stat(conn, fbref, stat)
                log.info(f"  {stat:18}: {n}")
                time.sleep(1)
            except Exception as e:
                log.error(f"  {stat} FAILED: {e}")
    finally:
        try:
            fbref.quit()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=list(LEAGUE_DISPLAY) + ["all"], default="all")
    ap.add_argument("--season", choices=SEASONS + ["all"], default="all")
    ap.add_argument("--stat",   choices=list(STAT_TABLES) + ["all"], default="all")
    ap.add_argument("--skip-schedule", action="store_true",
                    help="Only fetch team stats, skip the matches table")
    args = ap.parse_args()

    init_schema()

    leagues = list(LEAGUE_DISPLAY) if args.league == "all" else [args.league]
    seasons = SEASONS                if args.season == "all" else [args.season]
    stats   = list(STAT_TABLES)      if args.stat   == "all" else [args.stat]

    with get_connection() as conn:
        for league_dir in leagues:
            for season in seasons:
                process(conn, league_dir, season, stats, args.skip_schedule)
                # Commit each (league, season) so a crash later doesn't lose earlier work.
                conn.commit()

    log.info("Done.")


if __name__ == "__main__":
    main()
