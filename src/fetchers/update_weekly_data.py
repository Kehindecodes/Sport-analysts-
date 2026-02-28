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

# Default season - used if no seasons specified
CURRENT_SEASON = "2526"
DEFAULT_SEASONS = ["2526"]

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


def update_league(league: str, seasons=None, fbref_instance: Optional[SeleniumFBref] = None):
    """Update data for a single league for specific seasons."""
    if seasons is None:
        seasons = DEFAULT_SEASONS

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    league_safe_name = league.replace(" ", "_").replace("-", "_")
    raw_data_dir = os.path.join(base_dir, "data", "raw", league_safe_name)
    os.makedirs(raw_data_dir, exist_ok=True)

    logging.info(f"Updating {league} for seasons {seasons}...")

    for season in seasons:
        logging.info(f"--- Processing {league} - Season {season} ---")
        should_quit = False
        try:
            # Use SeleniumFBref with headless=True for stability in background
            fbref = SeleniumFBref(leagues=[league], seasons=[season], headless=True, no_cache=True)
            should_quit = True
        except Exception as e:
             logging.error(f"Failed to initialize FBref for {season}: {e}")
             continue

        try:
            # 1. Schedule
            schedule_path = os.path.join(raw_data_dir, "schedule.csv")
            logging.info(f"Fetching schedule for {season}...")
            schedule = fbref.read_schedule()
            if not schedule.empty:
                # Deduplicate only for the specific season
                if os.path.exists(schedule_path):
                    try:
                        existing = pd.read_csv(schedule_path)
                        if 'date' in existing.columns:
                            existing['date'] = pd.to_datetime(existing['date'], errors='coerce')
                            # Simple date-based filter for recent seasons
                            if season == "2526":
                                cutoff = pd.Timestamp("2025-07-01")
                                existing = existing[existing['date'] < cutoff]
                            elif season == "2425":
                                start_dt = pd.Timestamp("2024-07-01")
                                end_dt = pd.Timestamp("2025-07-01")
                                existing = existing[~((existing['date'] >= start_dt) & (existing['date'] < end_dt))]
                            # For older seasons, more complex logic or just overwrite?
                            # For now, focus on the user's need for latest/consistent data
                            existing.to_csv(schedule_path, index=False)
                    except Exception as e:
                        logging.warning(f"Could not filter schedule: {e}")

                schedule.to_csv(schedule_path, mode='a', header=not os.path.exists(schedule_path), index=False)
                logging.info(f"Saved {len(schedule)} schedule rows for {season}.")

            time.sleep(5)

            # 2. Team Possession Stats
            team_poss_path = os.path.join(raw_data_dir, "team_possession_stats.csv")
            logging.info(f"Fetching team possession for {season}...")
            try:
                poss = fbref.read_team_match_stats(stat_type="possession")
                if not poss.empty:
                    # Deduplicate using text-based matching (robust for multi-header CSVs)
                    try:
                        if os.path.exists(team_poss_path):
                            with open(team_poss_path, 'r') as f:
                                lines = f.readlines()
                            headers = lines[:3]
                            data_lines = lines[3:]
                            season_str = f",{season},"
                            filtered_lines = [l for l in data_lines if season_str not in l]
                            with open(team_poss_path, 'w') as f:
                                f.writelines(headers + filtered_lines)
                    except Exception as e:
                        logging.warning(f"Error deduplicating {os.path.basename(team_poss_path)}: {e}")

                    header_needed = not os.path.exists(team_poss_path)
                    poss.to_csv(team_poss_path, mode='a', header=header_needed)
                    logging.info(f"Saved {len(poss)} possession rows.")
            except Exception as e:
                logging.error(f"Error fetching possession: {e}")

            time.sleep(5)

            # 3. Team Passing Stats
            team_pass_path = os.path.join(raw_data_dir, "team_passing_stats.csv")
            logging.info(f"Fetching team passing for {season}...")
            try:
                passing = fbref.read_team_match_stats(stat_type="passing")
                if not passing.empty:
                    try:
                        if os.path.exists(team_pass_path):
                            with open(team_pass_path, 'r') as f:
                                lines = f.readlines()
                            headers = lines[:3]
                            data_lines = lines[3:]
                            season_str = f",{season},"
                            filtered_lines = [l for l in data_lines if season_str not in l]
                            with open(team_pass_path, 'w') as f:
                                f.writelines(headers + filtered_lines)
                    except Exception as e:
                        logging.warning(f"Error deduplicating {os.path.basename(team_pass_path)}: {e}")

                    header_needed = not os.path.exists(team_pass_path)
                    passing.to_csv(team_pass_path, mode='a', header=header_needed, index=False)
                    logging.info(f"Saved {len(passing)} passing rows.")
            except Exception as e:
                logging.error(f"Error fetching passing: {e}")

            time.sleep(5)

            # 4. Player Stats
            player_stats_path = os.path.join(raw_data_dir, "player_summary_stats.csv")
            logging.info(f"Fetching player summary stats for {season}...")
            try:
                player_stats = fbref.read_player_match_stats(stat_type="summary")
                if not player_stats.empty:
                    try:
                        if os.path.exists(player_stats_path):
                            with open(player_stats_path, 'r') as f:
                                lines = f.readlines()
                            headers = lines[:3]
                            data_lines = lines[3:]
                            season_str = f",{season},"
                            filtered_lines = [l for l in data_lines if season_str not in l]
                            with open(player_stats_path, 'w') as f:
                                f.writelines(headers + filtered_lines)
                    except Exception as e:
                        logging.warning(f"Error deduplicating {os.path.basename(player_stats_path)}: {e}")

                    header_needed = not os.path.exists(player_stats_path)
                    player_stats.to_csv(player_stats_path, mode='a', header=header_needed)
                    logging.info(f"Saved {len(player_stats)} player stats rows.")
            except Exception as e:
                logging.error(f"Error fetching player stats: {e}")

            time.sleep(5)

            # 5. Team Shooting Stats
            team_shooting_path = os.path.join(raw_data_dir, "team_shooting_stats.csv")
            logging.info(f"Fetching team shooting for {season}...")
            try:
                shooting = fbref.read_team_match_stats(stat_type="shooting")
                if not shooting.empty:
                    try:
                        if os.path.exists(team_shooting_path):
                            with open(team_shooting_path, 'r') as f:
                                lines = f.readlines()
                            headers = lines[:3]
                            data_lines = lines[3:]
                            season_str = f",{season},"
                            filtered_lines = [l for l in data_lines if season_str not in l]
                            with open(team_shooting_path, 'w') as f:
                                f.writelines(headers + filtered_lines)
                    except Exception as e:
                        logging.warning(f"Error deduplicating {os.path.basename(team_shooting_path)}: {e}")

                    header_needed = not os.path.exists(team_shooting_path)
                    shooting.to_csv(team_shooting_path, mode='a', header=header_needed)
                    logging.info(f"Saved {len(shooting)} shooting rows.")
            except Exception as e:
                logging.error(f"Error fetching shooting: {e}")

            time.sleep(5)

            # 6. Team Passing Types Stats
            team_passing_types_path = os.path.join(raw_data_dir, "team_passing_types_stats.csv")
            logging.info(f"Fetching team passing types for {season}...")
            try:
                passing_types = fbref.read_team_match_stats(stat_type="passing_types")
                if not passing_types.empty:
                    try:
                        if os.path.exists(team_passing_types_path):
                            with open(team_passing_types_path, 'r') as f:
                                lines = f.readlines()
                            headers = lines[:3]
                            data_lines = lines[3:]
                            season_str = f",{season},"
                            filtered_lines = [l for l in data_lines if season_str not in l]
                            with open(team_passing_types_path, 'w') as f:
                                f.writelines(headers + filtered_lines)
                    except Exception as e:
                        logging.warning(f"Error deduplicating {os.path.basename(team_passing_types_path)}: {e}")

                    header_needed = not os.path.exists(team_passing_types_path)
                    passing_types.to_csv(team_passing_types_path, mode='a', header=header_needed)
                    logging.info(f"Saved {len(passing_types)} passing types rows.")
            except Exception as e:
                logging.error(f"Error fetching passing types: {e}")

            logging.info(f"Completed {league} - {season}.")

        except Exception as e:
            logging.error(f"Critical error for {league} - {season}: {e}")
        finally:
            if should_quit and fbref:
                fbref.quit()

        time.sleep(10) # Delay between seasons


def update_all_leagues(seasons=None):
    """Update all supported leagues."""
    if seasons is None:
        seasons = DEFAULT_SEASONS
    logging.info(f"Starting update for {len(LEAGUES)} leagues, seasons {seasons}...")

    for league in LEAGUES:
        update_league(league, seasons=seasons)
        time.sleep(10)  # Delay between leagues
    logging.info("Update complete!")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Efficient football data update")
    parser.add_argument("--league", type=str, help="Specific league to update (e.g., 'ENG-Premier League')")
    parser.add_argument("--seasons", type=str, nargs="+", help="Seasons to update (e.g., '2425 2526')")
    args = parser.parse_args()

    seasons_to_use = args.seasons if args.seasons else DEFAULT_SEASONS

    if args.league:
        if args.league not in LEAGUES:
            logging.warning(f"League '{args.league}' not in known list. Attempting anyway...")
        update_league(args.league, seasons=seasons_to_use)
    else:
        update_all_leagues(seasons=seasons_to_use)
