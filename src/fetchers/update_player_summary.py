#!/usr/bin/env python3
"""
Reusable script to update player summary stats incrementally.
Fetches only new data from the last date in existing file up to today.
Supports multiple leagues via command-line argument.

Usage:
    python update_player_summary.py --league "ITA-Serie A"
    python update_player_summary.py --league "ENG-Premier League"
"""
import soccerdata
import pandas as pd
import os
import time
import logging
import argparse
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# League to directory mapping
LEAGUE_DIRS = {
    "ITA-Serie A": "ITA_Serie_A",
    "ENG-Premier League": "ENG_Premier_League",
    "ESP-La Liga": "ESP_La_Liga",
    "GER-Bundesliga": "GER_Bundesliga",
    "FRA-Ligue 1": "FRA_Ligue_1",
}

def get_current_season():
    """Get current season in YYMM format (e.g., '2526' for 2025-26)."""
    now = datetime.now()
    year = now.year
    month = now.month
    # Football season typically runs Aug-May
    if month >= 8:  # Aug onwards = new season
        return f"{str(year)[-2:]}{str(year+1)[-2:]}"
    else:  # Jan-Jul = still previous season
        return f"{str(year-1)[-2:]}{str(year)[-2:]}"

def get_last_date_from_file(filepath):
    """Extract the last date from existing player summary file."""
    if not os.path.exists(filepath):
        return None

    try:
        # Read with low_memory=False to handle mixed types
        df = pd.read_csv(filepath, low_memory=False)

        # Skip header rows (first 2 rows are usually headers)
        df = df.iloc[2:].reset_index(drop=True)

        # The game column contains date, e.g., "2025-08-23 Genoa-Lecce"
        # Column might be 'game' or at index 2
        game_col = None
        for col in df.columns:
            if 'game' in str(col).lower():
                game_col = col
                break

        if game_col is None and len(df.columns) > 2:
            game_col = df.columns[2]  # Usually 3rd column

        if game_col is None:
            return None

        # Extract dates from game column
        dates = df[game_col].dropna().astype(str)
        dates = dates[dates.str.match(r'^\d{4}-\d{2}-\d{2}.*', na=False)]

        if dates.empty:
            return None

        # Extract just the date part
        date_strs = dates.str[:10]
        parsed_dates = pd.to_datetime(date_strs, errors='coerce')
        valid_dates = parsed_dates.dropna()

        if valid_dates.empty:
            return None

        return valid_dates.max().date()
    except Exception as e:
        logging.error(f"Error reading file: {e}")
        return None

def fetch_player_summary(league, output_dir):
    """Fetch player summary stats and update existing file."""
    output_path = os.path.join(output_dir, "player_summary_stats.csv")
    file_exists = os.path.exists(output_path)

    # Get last date from existing file
    last_date = get_last_date_from_file(output_path) if file_exists else None
    if last_date:
        logging.info(f"Last date in existing data: {last_date}")
    elif file_exists:
        logging.info("Existing file found but couldn't determine last date. Will fetch current season and merge.")
    else:
        logging.info("No existing data found. Will fetch all current season.")

    current_season = get_current_season()
    logging.info(f"Current season: {current_season}")

    # Fetch current season data
    logging.info(f"Fetching {league} player summary for season {current_season}...")

    try:
        fbref = soccerdata.FBref(leagues=[league], seasons=[current_season])
        new_data = fbref.read_player_match_stats(stat_type="summary")

        if new_data.empty:
            logging.warning("No data retrieved!")
            return

        logging.info(f"Fetched {len(new_data)} rows")

        # Reset index to make columns accessible
        new_data_reset = new_data.reset_index()

        # If we have a last date, filter to only new data
        if last_date:
            # Find game/date column
            game_col = None
            for col in new_data_reset.columns:
                col_str = str(col).lower()
                if 'game' in col_str:
                    game_col = col
                    break

            if game_col:
                # Extract date from game column
                new_data_reset['_temp_date'] = pd.to_datetime(
                    new_data_reset[game_col].astype(str).str[:10],
                    errors='coerce'
                )

                # Filter to only dates after last_date
                new_data_reset = new_data_reset[
                    new_data_reset['_temp_date'] > pd.Timestamp(last_date)
                ]
                new_data_reset = new_data_reset.drop(columns=['_temp_date'])

                logging.info(f"Filtered to {len(new_data_reset)} new rows after {last_date}")

                if new_data_reset.empty:
                    logging.info("No new data to add")
                    return

        # Always append if file exists (even if we couldn't detect last_date)
        if file_exists:
            existing_df = pd.read_csv(output_path, low_memory=False)
            logging.info(f"Existing file has {len(existing_df)} rows")

            # Append new data
            combined = pd.concat([existing_df, new_data_reset], ignore_index=True)

            # Remove duplicates based on game, team, player
            dup_cols = []
            for col in combined.columns:
                col_str = str(col).lower()
                if 'game' in col_str or 'team' in col_str or 'player' in col_str:
                    dup_cols.append(col)

            if dup_cols:
                before = len(combined)
                combined = combined.drop_duplicates(subset=dup_cols, keep='last')
                after = len(combined)
                logging.info(f"Removed {before - after} duplicates")

            combined.to_csv(output_path, index=False)
            logging.info(f"Updated file with {len(combined)} total rows")
        else:
            # Save as new file only if no existing file
            new_data_reset.to_csv(output_path, index=False)
            logging.info(f"Saved {len(new_data_reset)} rows to {output_path}")

    except Exception as e:
        logging.error(f"Error fetching data: {e}")
        raise

def main():
    parser = argparse.ArgumentParser(description='Update player summary stats for a league')
    parser.add_argument('--league', type=str, required=True,
                       help='League name (e.g., "ITA-Serie A", "ENG-Premier League")')
    args = parser.parse_args()

    league = args.league

    # Determine output directory
    if league in LEAGUE_DIRS:
        league_dir = LEAGUE_DIRS[league]
    else:
        # Create directory name from league
        league_dir = league.replace("-", "_").replace(" ", "_")

    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    output_dir = os.path.join(base_dir, "data", "raw", league_dir)
    os.makedirs(output_dir, exist_ok=True)

    logging.info(f"Output directory: {output_dir}")

    fetch_player_summary(league, output_dir)

if __name__ == "__main__":
    main()
