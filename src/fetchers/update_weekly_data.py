#!/usr/bin/env python3
"""
Efficient weekly update script for football data.
Only fetches the current season (2526) to get latest gameweek data.
Includes deduplication to prevent duplicate entries.

Usage:
    python3 update_weekly_data.py                    # Update all leagues
    python3 update_weekly_data.py --league "ENG-Premier League"  # Update single league
"""

import soccerdata
import pandas as pd
import os
import time
import logging
import argparse
from typing import Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Current season - update this at start of each season
CURRENT_SEASON = "2526"

# All supported leagues
LEAGUES = [
    "ENG-Premier League",
    "ESP-La Liga",
    "ITA-Serie A",
    "GER-Bundesliga",
    "FRA-Ligue 1"
]

try:
    from selenium_fbref import SeleniumFBref
except ImportError:
    # Fallback/Try relative if run as module
    try:
        from .selenium_fbref import SeleniumFBref
    except ImportError:
        # Try absolute package path
        from src.fetchers.selenium_fbref import SeleniumFBref


def deduplicate_csv_file(file_path, num_header_rows=3):
    """Remove duplicate entries for the current season from a CSV file."""
    if not os.path.exists(file_path):
        return

    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()

        if len(lines) <= num_header_rows:
            return

        headers = lines[:num_header_rows]
        data_lines = lines[num_header_rows:]

        # Filter out current season data (will be replaced by fresh fetch)
        filtered_lines = []
        season_str = f",{CURRENT_SEASON},"
        removed_count = 0
        for line in data_lines:
            if season_str not in line:
                filtered_lines.append(line)
            else:
                removed_count += 1

        with open(file_path, 'w') as f:
            f.writelines(headers + filtered_lines)

        if removed_count > 0:
            logging.info(f"Removed {removed_count} existing {CURRENT_SEASON} entries from {os.path.basename(file_path)}")

    except Exception as e:
        logging.warning(f"Could not deduplicate {file_path}: {e}")


def update_league(league: str, fbref_instance: Optional[SeleniumFBref] = None):
    """Update data for a single league with only the current season."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    league_safe_name = league.replace(" ", "_").replace("-", "_")
    raw_data_dir = os.path.join(base_dir, "data", "raw", league_safe_name)
    os.makedirs(raw_data_dir, exist_ok=True)

    logging.info(f"Updating {league} for season {CURRENT_SEASON}...")

    should_quit = False
    if fbref_instance is None:
        try:
            # Use SeleniumFBref with visible browser to allow CAPTCHA solving
            fbref = SeleniumFBref(leagues=[league], seasons=[CURRENT_SEASON], headless=False)
            should_quit = True
        except Exception as e:
             logging.error(f"Failed to initialize FBref: {e}")
             return
    else:
        # Re-use instance but update league (tricky with soccerdata, better to use new instance or update leagues attr)
        # soccerdata.FBref isn't designed to switch leagues easily after init dynamically for single fetch.
        # But we can try to update 'leagues' attribute if SeleniumFBref allows re-init of some sort.
        # However, for simplicity and robustness, creating a new instance is safer but opens multiple windows.
        # Better: Pass existing driver? SeleniumFBref handles its own driver.
        # Let's fallback to creating new instance if passed one is not compatible.
        fbref = fbref_instance

    try:
        # 1. Schedule
        schedule_path = os.path.join(raw_data_dir, "schedule.csv")
        logging.info("Fetching schedule...")
        schedule = fbref.read_schedule(force_cache=True)
        if not schedule.empty:
            # For schedule, filter by date range for current season
            if os.path.exists(schedule_path):
                try:
                    existing = pd.read_csv(schedule_path)
                    if 'date' in existing.columns:
                        existing['date'] = pd.to_datetime(existing['date'], errors='coerce')
                        # Remove current season entries (after July 2025)
                        cutoff = pd.Timestamp("2025-07-01")
                        existing = existing[existing['date'] < cutoff]
                        existing.to_csv(schedule_path, index=False)
                except Exception as e:
                    logging.warning(f"Could not filter schedule: {e}")

            schedule.to_csv(schedule_path, mode='a', header=not os.path.exists(schedule_path), index=False)
            logging.info(f"Saved {len(schedule)} schedule rows.")

        time.sleep(5)  # Delay

        # 2. Team Possession Stats
        team_poss_path = os.path.join(raw_data_dir, "team_possession_stats.csv")
        logging.info("Fetching team possession...")
        try:
            poss = fbref.read_team_match_stats(stat_type="possession", force_cache=True)
            if not poss.empty:
                deduplicate_csv_file(team_poss_path)
                if os.path.exists(team_poss_path):
                    poss.to_csv(team_poss_path, mode='a', header=False)
                else:
                    poss.to_csv(team_poss_path)
                logging.info(f"Saved {len(poss)} possession rows.")
        except Exception as e:
            logging.error(f"Error fetching possession: {e}")

        time.sleep(5)

        # 3. Team Passing Stats
        team_pass_path = os.path.join(raw_data_dir, "team_passing_stats.csv")
        logging.info("Fetching team passing...")
        try:
            passing = fbref.read_team_match_stats(stat_type="passing", force_cache=True)
            if not passing.empty:
                deduplicate_csv_file(team_pass_path)
                if os.path.exists(team_pass_path):
                    passing.to_csv(team_pass_path, mode='a', header=False, index=False)
                else:
                    passing.to_csv(team_pass_path, index=False)
                logging.info(f"Saved {len(passing)} passing rows.")
        except Exception as e:
            logging.error(f"Error fetching passing: {e}")

        time.sleep(5)

        # 4. Player Stats (current season only)
        player_stats_path = os.path.join(raw_data_dir, "player_summary_stats.csv")
        logging.info("Fetching player summary stats...")
        try:
            # Player stats might be huge
            player_stats = fbref.read_player_match_stats(stat_type="summary", force_cache=True)
            if not player_stats.empty:
                deduplicate_csv_file(player_stats_path)
                if os.path.exists(player_stats_path):
                    player_stats.to_csv(player_stats_path, mode='a', header=False)
                else:
                    player_stats.to_csv(player_stats_path)
                logging.info(f"Saved {len(player_stats)} player stats rows.")
        except Exception as e:
            logging.error(f"Error fetching player stats: {e}")

        logging.info(f"Completed player stats.")
        time.sleep(5)

        # 5. Team Shooting Stats
        team_shooting_path = os.path.join(raw_data_dir, "team_shooting_stats.csv")
        logging.info("Fetching team shooting...")
        try:
            shooting = fbref.read_team_match_stats(stat_type="shooting", force_cache=True)
            if not shooting.empty:
                deduplicate_csv_file(team_shooting_path)
                if os.path.exists(team_shooting_path):
                    shooting.to_csv(team_shooting_path, mode='a', header=False)
                else:
                    shooting.to_csv(team_shooting_path)
                logging.info(f"Saved {len(shooting)} shooting rows.")
        except Exception as e:
            logging.error(f"Error fetching shooting: {e}")

        time.sleep(5)

        # 6. Team Passing Types Stats
        team_passing_types_path = os.path.join(raw_data_dir, "team_passing_types_stats.csv")
        logging.info("Fetching team passing types...")
        try:
            passing_types = fbref.read_team_match_stats(stat_type="passing_types", force_cache=True)
            if not passing_types.empty:
                deduplicate_csv_file(team_passing_types_path)
                if os.path.exists(team_passing_types_path):
                    passing_types.to_csv(team_passing_types_path, mode='a', header=False)
                else:
                    passing_types.to_csv(team_passing_types_path)
                logging.info(f"Saved {len(passing_types)} passing types rows.")
        except Exception as e:
            logging.error(f"Error fetching passing types: {e}")

        logging.info(f"Completed {league}.")

    except Exception as e:
        logging.error(f"Critical error for {league}: {e}")
    finally:
        if should_quit and fbref:
            fbref.quit()


def update_all_leagues():
    """Update all supported leagues."""
    logging.info(f"Starting weekly update for {len(LEAGUES)} leagues...")

    # Ideally reuse Selenium instance, but soccerdata is rigid (one league per instance typically or complex caching)
    # Using one instance for ALL leagues is possible if we pass list of leagues:
    # fbref = SeleniumFBref(leagues=LEAGUES, ...)
    # But update_league function is designed for iteration.
    # Let's try to do it one by one for robustness, user will see window open/close.

    for league in LEAGUES:
        update_league(league)
        time.sleep(10)  # Delay between leagues
    logging.info("Weekly update complete!")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Efficient weekly football data update")
    parser.add_argument("--league", type=str, help="Specific league to update (e.g., 'ENG-Premier League')")
    args = parser.parse_args()

    if args.league:
        if args.league not in LEAGUES:
            logging.warning(f"League '{args.league}' not in known list. Attempting anyway...")
        update_league(args.league)
    else:
        update_all_leagues()
