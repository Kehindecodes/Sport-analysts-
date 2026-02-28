#!/usr/bin/env python3
"""Fetch La Liga or Premier League team stats (all 4 types) for seasons 2122-2526"""
import soccerdata
import pandas as pd
import os
import time
import logging
import argparse
from utils import prepare_for_csv

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

LEAGUE_DIR_MAP = {
    "ENG-Premier League": "ENG_Premier_League",
    "ESP-La Liga": "ESP_La_Liga",
}

STAT_TYPES = ["passing", "possession", "shooting", "passing_types"]

def fetch_league(league):
    league_dir = LEAGUE_DIR_MAP[league]
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    output_dir = os.path.join(base_dir, "data", "raw", league_dir)
    os.makedirs(output_dir, exist_ok=True)

    seasons = ["2122", "2223", "2324", "2425", "2526"]

    for stat_type in STAT_TYPES:
        file_name = f"team_{stat_type}_stats.csv"
        if stat_type == "passing_types":
            file_name = "team_passing_types_stats.csv"
        output_path = os.path.join(output_dir, file_name)

        logging.info(f"\n=== Fetching {stat_type} for {league} ===")
        all_dfs = []

        for season in seasons:
            logging.info(f"Fetching {league} - {season}...")
            try:
                fbref = soccerdata.FBref(leagues=[league], seasons=[season])
                data = fbref.read_team_match_stats(stat_type=stat_type)
                if not data.empty:
                    logging.info(f"  -> {len(data)} rows")
                    all_dfs.append(data)
                time.sleep(3)
            except Exception as e:
                logging.error(f"Error {season}: {e}")

        if all_dfs:
            combined = pd.concat(all_dfs)
            combined = prepare_for_csv(combined)
            date_col = next((c for c in combined.columns if 'date' in str(c).lower()), None)
            team_col = next((c for c in combined.columns if 'team' in str(c).lower()), None)
            if date_col and team_col:
                before = len(combined)
                combined = combined.drop_duplicates(subset=[date_col, team_col])
                logging.info(f"Removed {before - len(combined)} duplicates")
            combined.to_csv(output_path, index=False)
            logging.info(f"Saved {len(combined)} rows to {file_name}")
            if 'season' in combined.columns:
                print(combined.groupby('season').size())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--league', required=True)
    args = parser.parse_args()
    fetch_league(args.league)
