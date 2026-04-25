"""
Weekly raw.db update across all configured leagues for the current season.

Pulls schedule + all four team-stat tables. fbref only publishes stats for
completed matches, so the script naturally stops at the last past gameweek;
upserts heal anything previously missing.

    .venv_scraper/bin/python -m src.fetchers.update_weekly_db
    .venv_scraper/bin/python -m src.fetchers.update_weekly_db --league ENG_Premier_League
    .venv_scraper/bin/python -m src.fetchers.update_weekly_db --league ENG_Premier_League --league ESP_La_Liga
    .venv_scraper/bin/python -m src.fetchers.update_weekly_db --season 2526

Run from repo root with the scraper venv.
"""
import argparse
import logging
import time
from datetime import date

from src.utils.csv_to_raw_db import LEAGUE_DISPLAY
from src.utils.raw_db import get_connection, init_schema
from src.fetchers.fetch_to_raw_db import process, STAT_TABLES

log = logging.getLogger(__name__)


def current_season(today=None) -> str:
    """Football season starts in August. e.g. 2025-08-01 → '2526'."""
    today = today or date.today()
    yy = today.year % 100
    if today.month >= 8:
        return f"{yy:02d}{(yy + 1) % 100:02d}"
    return f"{(yy - 1) % 100:02d}{yy:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--league", action="append", choices=list(LEAGUE_DISPLAY), default=None,
        help="Repeat to limit to specific leagues (default: all configured)",
    )
    ap.add_argument("--season", default=None, help="e.g. 2526; defaults to current season")
    args = ap.parse_args()

    leagues = args.league or list(LEAGUE_DISPLAY)
    season = args.season or current_season()
    stats = list(STAT_TABLES)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log.info(f"Updating {leagues} for season {season}")

    init_schema()
    started = time.time()
    with get_connection() as conn:
        for league_dir in leagues:
            process(conn, league_dir, season, stats, skip_schedule=False)
            conn.commit()
    log.info(f"Done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
