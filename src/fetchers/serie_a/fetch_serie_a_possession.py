#!/usr/bin/env python3
"""
Fetch Serie A team possession stats season by season.
Seasons: 2122, 2223, 2324, 2425, 2526
"""
import soccerdata
import pandas as pd
import os
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_serie_a_possession():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "data", "raw", "ITA_Serie_A")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "team_possession_stats.csv")

    league = "ITA-Serie A"
    seasons = ["2122", "2223", "2324", "2425", "2526"]

    all_dfs = []

    for season in seasons:
        logging.info(f"Fetching {league} - Season {season}...")
        try:
            fbref = soccerdata.FBref(leagues=[league], seasons=[season])
            poss = fbref.read_team_match_stats(stat_type="possession")

            if not poss.empty:
                logging.info(f"  -> Got {len(poss)} rows for {season}")
                all_dfs.append(poss)
            else:
                logging.warning(f"  -> No data for {season}")

            # Be nice to FBref servers
            time.sleep(3)

        except Exception as e:
            logging.error(f"Error fetching {season}: {e}")
            continue

    if all_dfs:
        # Combine all seasons
        combined = pd.concat(all_dfs, ignore_index=False)

        # Reset index to make columns accessible
        combined_reset = combined.reset_index()

        # Print columns to debug
        logging.info(f"Columns after reset: {list(combined_reset.columns[:10])}...")

        # Find the actual column names for date and team
        # They might be tuples due to MultiIndex
        date_col = None
        team_col = None
        for col in combined_reset.columns:
            col_str = str(col).lower()
            if 'date' in col_str and date_col is None:
                date_col = col
            if 'team' in col_str and team_col is None:
                team_col = col

        # Dedupe if we found the columns
        if date_col is not None and team_col is not None:
            before = len(combined_reset)
            combined_reset = combined_reset.drop_duplicates(subset=[date_col, team_col])
            after = len(combined_reset)
            logging.info(f"Removed {before - after} duplicate rows (using {date_col}, {team_col})")
        else:
            logging.warning(f"Could not find date/team columns for dedup. Date: {date_col}, Team: {team_col}")

        # Save
        combined_reset.to_csv(output_path, index=False)
        logging.info(f"Saved {len(combined_reset)} total rows to {output_path}")

        # Print summary by season
        if 'season' in combined_reset.columns:
            print("\n=== Summary by Season ===")
            print(combined_reset.groupby('season').size())
    else:
        logging.error("No data retrieved!")

if __name__ == "__main__":
    fetch_serie_a_possession()
