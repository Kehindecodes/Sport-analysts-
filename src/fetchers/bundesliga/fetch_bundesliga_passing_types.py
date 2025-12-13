#!/usr/bin/env python3
"""Fetch Bundesliga team passing types stats (seasons 2122-2526)"""
import soccerdata
import pandas as pd
import os
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    output_dir = os.path.join(base_dir, "data", "raw", "GER_Bundesliga")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "team_passing_types_stats.csv")
    logging.info(f"Output: {output_path}")

    league, seasons = "GER-Bundesliga", ["2122", "2223", "2324", "2425", "2526"]
    all_dfs = []

    for season in seasons:
        logging.info(f"Fetching {league} - {season}...")
        try:
            fbref = soccerdata.FBref(leagues=[league], seasons=[season])
            data = fbref.read_team_match_stats(stat_type="passing_types")
            if not data.empty:
                logging.info(f"  -> {len(data)} rows")
                all_dfs.append(data)
            time.sleep(3)
        except Exception as e:
            logging.error(f"Error {season}: {e}")

    if all_dfs:
        combined = pd.concat(all_dfs).reset_index()
        date_col = next((c for c in combined.columns if 'date' in str(c).lower()), None)
        team_col = next((c for c in combined.columns if 'team' in str(c).lower()), None)
        if date_col and team_col:
            before = len(combined)
            combined = combined.drop_duplicates(subset=[date_col, team_col])
            logging.info(f"Removed {before - len(combined)} duplicates")
        combined.to_csv(output_path, index=False)
        logging.info(f"Saved {len(combined)} rows")
        if 'season' in combined.columns:
            print("\n=== Summary ===")
            print(combined.groupby('season').size())

if __name__ == "__main__":
    fetch()
