import soccerdata
import pandas as pd
import os
import logging

# Configure logging to see soccerdata output
logging.basicConfig(level=logging.INFO)

def fetch_team_stats_debug():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")

    seasons = ["2526"]
    leagues = ["ENG-Premier League"] # Just one league for test

    print("Fetching team match stats for PL 25/26...")

    try:
        fbref = soccerdata.FBref(leagues=leagues, seasons=seasons)
        print("Initialized FBref.")

        ts = fbref.read_team_match_stats(stat_type="possession")
        print(f"Fetched possession: {len(ts)} rows")

        tp = fbref.read_team_match_stats(stat_type="passing")
        print(f"Fetched passing: {len(tp)} rows")

        # Save to debug files
        ts.to_csv(os.path.join(raw_data_dir, "team_possession_debug.csv"))
        tp.to_csv(os.path.join(raw_data_dir, "team_passing_debug.csv"))
        print("Saved debug files.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    fetch_team_stats_debug()
