"""
Refresh src/data/raw/<league_dir>/schedule.csv with the current fbref schedule,
including unplayed future fixtures (which fetch_to_raw_db drops because they
have no game_id yet).

Run from repo root with the scraper venv:

    .venv_scraper/bin/python -m src.fetchers.refresh_schedule
    .venv_scraper/bin/python -m src.fetchers.refresh_schedule --league ENG_Premier_League
"""
import argparse
import logging
import os

import pandas as pd

# Reuse the soccerdata monkey-patch from fetch_to_raw_db so en-dashes in scores
# don't get mangled.
from . import fetch_to_raw_db  # noqa: F401  (side-effect: patches _parse_table)
from .improved_selenium_fbref import ImprovedSeleniumFBref
from src.utils.csv_to_raw_db import LEAGUE_DISPLAY

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

CURRENT_SEASON = "2526"

RAW_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "raw",
)


def refresh(league_dir: str, season: str = CURRENT_SEASON) -> int:
    league_name = LEAGUE_DISPLAY[league_dir]
    out_dir = os.path.join(RAW_ROOT, league_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "schedule.csv")

    fbref = ImprovedSeleniumFBref(
        leagues=[league_name],
        seasons=[season],
        no_cache=True,
        headless=False,
    )
    try:
        fresh = fbref.read_schedule().reset_index()
    finally:
        try:
            fbref.quit()
        except Exception:
            pass

    if fresh.empty:
        log.warning(f"  {league_dir} {season}: empty schedule")
        return 0

    # Merge with existing rows from prior seasons (we only refresh the current one).
    if os.path.exists(out_path):
        try:
            existing = pd.read_csv(out_path)
            existing = existing[existing["season"].astype(str) != season]
            combined = pd.concat([existing, fresh], ignore_index=True)
        except Exception as e:
            log.warning(f"  could not merge with existing {out_path}: {e}")
            combined = fresh
    else:
        combined = fresh

    combined.to_csv(out_path, index=False)
    log.info(f"  {league_dir} {season}: wrote {len(fresh)} rows ({len(combined)} total) -> {out_path}")
    return len(fresh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=list(LEAGUE_DISPLAY) + ["all"], default="all")
    ap.add_argument("--season", default=CURRENT_SEASON)
    args = ap.parse_args()

    leagues = list(LEAGUE_DISPLAY) if args.league == "all" else [args.league]
    for league_dir in leagues:
        try:
            refresh(league_dir, args.season)
        except Exception as e:
            log.error(f"{league_dir} FAILED: {e}")


if __name__ == "__main__":
    main()
