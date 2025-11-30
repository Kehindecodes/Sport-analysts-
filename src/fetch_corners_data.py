import soccerdata
import pandas as pd
import os
import time
import logging
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_corners_data_for_league(league):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Create league-specific directory
    league_safe_name = league.replace(" ", "_").replace("-", "_")
    raw_data_dir = os.path.join(base_dir, "data", "raw", league_safe_name)
    os.makedirs(raw_data_dir, exist_ok=True)

    seasons = ["2122", "2223", "2324", "2425", "2526"]

    # File paths
    shooting_path = os.path.join(raw_data_dir, "team_shooting_stats.csv")
    passing_types_path = os.path.join(raw_data_dir, "team_passing_types_stats.csv")

    for season in seasons:
        logging.info(f"Starting corners data fetch for {league} - Season {season}...")

        try:
            fbref = soccerdata.FBref(leagues=[league], seasons=[season])

            # 1. Shooting (for Shots on Target - SoT)
            logging.info("Fetching team shooting...")
            try:
                shooting = fbref.read_team_match_stats(stat_type="shooting")
                if not shooting.empty:
                    if os.path.exists(shooting_path):
                        shooting.to_csv(shooting_path, mode='a', header=False)
                    else:
                        shooting.to_csv(shooting_path)
                    logging.info(f"Saved {len(shooting)} shooting rows.")
            except Exception as e:
                logging.error(f"Error fetching shooting: {e}")

            # 2. Passing Types (for Corners - CK, and Crosses - Crs)
            logging.info("Fetching team passing types...")
            try:
                passing_types = fbref.read_team_match_stats(stat_type="passing_types")
                if not passing_types.empty:
                    if os.path.exists(passing_types_path):
                        passing_types.to_csv(passing_types_path, mode='a', header=False)
                    else:
                        passing_types.to_csv(passing_types_path)
                    logging.info(f"Saved {len(passing_types)} passing types rows.")
            except Exception as e:
                logging.error(f"Error fetching passing types: {e}")

            logging.info(f"Completed {league} - {season}.")
            time.sleep(2)

        except Exception as e:
            logging.error(f"Critical error for {league} - {season}: {e}")
            continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--league", type=str, required=True, help="League to fetch (e.g., 'ENG-Premier League')")
    args = parser.parse_args()

    fetch_corners_data_for_league(args.league)
