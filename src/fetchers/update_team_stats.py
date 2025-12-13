#!/usr/bin/env python3
"""
Update team stats for a league by fetching only the current season and merging new data.
This is for leagues that already have complete historical data but need the latest gameweek.

Usage:
    python update_team_stats.py --league "ENG-Premier League"
    python update_team_stats.py --league "ESP-La Liga"
"""
import soccerdata
import pandas as pd
import os
import argparse
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# League to directory mapping
LEAGUE_DIR_MAP = {
    "ENG-Premier League": "ENG_Premier_League",
    "ESP-La Liga": "ESP_La_Liga",
    "GER-Bundesliga": "GER_Bundesliga",
    "ITA-Serie A": "ITA_Serie_A",
    "FRA-Ligue 1": "FRA_Ligue_1"
}

STAT_TYPES = ["passing", "possession", "shooting", "passing_types"]

def get_current_season():
    """Determine current season based on date (e.g., 2526 for 2025-2026)"""
    now = datetime.now()
    if now.month >= 8:
        return f"{str(now.year)[2:]}{str(now.year + 1)[2:]}"
    else:
        return f"{str(now.year - 1)[2:]}{str(now.year)[2:]}"

def get_last_date_from_file(file_path):
    """Get the last date from an existing CSV file"""
    if not os.path.exists(file_path):
        return None

    try:
        df = pd.read_csv(file_path, low_memory=False)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            last_date = df['date'].max()
            if pd.notna(last_date):
                return last_date
    except Exception as e:
        logging.error(f"Error reading {file_path}: {e}")
    return None

def update_stat_file(league, league_dir, stat_type, base_dir):
    """Update a single stat file with new data from the current season"""
    output_dir = os.path.join(base_dir, "data", "raw", league_dir)

    file_name = f"team_{stat_type}_stats.csv"
    if stat_type == "passing_types":
        file_name = "team_passing_types_stats.csv"

    output_path = os.path.join(output_dir, file_name)

    last_date = get_last_date_from_file(output_path)
    if last_date:
        logging.info(f"{file_name}: Last date is {last_date.date()}")
    else:
        logging.warning(f"{file_name}: Could not determine last date, will merge all current season data")

    # Fetch current season data
    current_season = get_current_season()
    logging.info(f"Fetching {stat_type} for {league} season {current_season}...")

    try:
        fbref = soccerdata.FBref(leagues=[league], seasons=[current_season])
        new_data = fbref.read_team_match_stats(stat_type=stat_type)

        if new_data.empty:
            logging.warning(f"No data returned for {stat_type}")
            return 0

        new_data = new_data.reset_index()
        logging.info(f"Fetched {len(new_data)} rows")

        # Find date column
        date_col = next((c for c in new_data.columns if 'date' in str(c).lower()), None)
        team_col = next((c for c in new_data.columns if 'team' in str(c).lower()), None)

        if date_col:
            new_data[date_col] = pd.to_datetime(new_data[date_col], errors='coerce')

        # Filter to only new data (after last date)
        if last_date and date_col:
            new_data = new_data[new_data[date_col] > last_date]
            logging.info(f"Filtered to {len(new_data)} new rows (after {last_date.date()})")

        if len(new_data) == 0:
            logging.info(f"No new data to add for {file_name}")
            return 0

        # Load existing data and append
        if os.path.exists(output_path):
            existing_df = pd.read_csv(output_path, low_memory=False)
            if date_col and date_col in existing_df.columns:
                existing_df[date_col] = pd.to_datetime(existing_df[date_col], errors='coerce')

            # Combine
            combined = pd.concat([existing_df, new_data], ignore_index=True)

            # Remove duplicates
            if date_col and team_col and date_col in combined.columns and team_col in combined.columns:
                before = len(combined)
                combined = combined.drop_duplicates(subset=[date_col, team_col])
                logging.info(f"Removed {before - len(combined)} duplicates")

            combined.to_csv(output_path, index=False)
            new_rows = len(combined) - len(existing_df)
            logging.info(f"Added {new_rows} new rows to {file_name} (total: {len(combined)})")
            return new_rows
        else:
            new_data.to_csv(output_path, index=False)
            logging.info(f"Created new file {file_name} with {len(new_data)} rows")
            return len(new_data)

    except Exception as e:
        logging.error(f"Error fetching {stat_type}: {e}")
        return 0

def main():
    parser = argparse.ArgumentParser(description='Update team stats for a league')
    parser.add_argument('--league', required=True, help='League name (e.g., "ENG-Premier League")')
    args = parser.parse_args()

    league = args.league

    if league not in LEAGUE_DIR_MAP:
        logging.error(f"Unknown league: {league}")
        logging.info(f"Available leagues: {list(LEAGUE_DIR_MAP.keys())}")
        return

    league_dir = LEAGUE_DIR_MAP[league]
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    logging.info(f"Updating {league} team stats...")

    total_new_rows = 0
    for stat_type in STAT_TYPES:
        new_rows = update_stat_file(league, league_dir, stat_type, base_dir)
        total_new_rows += new_rows

    logging.info(f"\n=== COMPLETE ===")
    logging.info(f"Total new rows added: {total_new_rows}")

if __name__ == "__main__":
    main()
