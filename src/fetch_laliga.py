import soccerdata
import pandas as pd
import os

def fetch_laliga():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")

    seasons = ["2526"]
    leagues = ["ESP-La Liga"]

    print("Fetching La Liga 25/26...")
    try:
        fbref = soccerdata.FBref(leagues=leagues, seasons=seasons)
        ts = fbref.read_team_match_stats(stat_type="possession")
        print(f"Fetched {len(ts)} rows.")
        ts.to_csv(os.path.join(raw_data_dir, "laliga_test.csv"))
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    fetch_laliga()
