import soccerdata
import pandas as pd
import os

def fetch_missing_serie_a():
    seasons = ["2122", "2223", "2324", "2425", "2526"]
    print(f"Initializing FBref for Serie A (Seasons 21-26)...")
    fbref = soccerdata.FBref(leagues=["ITA-Serie A"], seasons=seasons)

    # 1. Passing Types
    print("Fetching Passing Types Stats (passing_types)...")
    types_df = fbref.read_team_match_stats(stat_type="passing_types")
    types_path = 'data/raw/ITA_Serie_A/team_passing_types_stats.csv'
    print(f"Fetched {len(types_df)} rows.")
    types_df.to_csv(types_path)
    print(f"Saved to {types_path}")

    # 2. Shooting
    print("\nFetching Shooting Stats (shooting)...")
    shooting_df = fbref.read_team_match_stats(stat_type="shooting")
    shooting_path = 'data/raw/ITA_Serie_A/team_shooting_stats.csv'
    print(f"Fetched {len(shooting_df)} rows.")
    shooting_df.to_csv(shooting_path)
    print(f"Saved to {shooting_path}")

    print("Done.")

if __name__ == "__main__":
    fetch_missing_serie_a()
