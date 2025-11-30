import sys
import os
import pandas as pd
sys.path.append('src')
from inference import ShotPredictor

print("Initializing ShotPredictor...")
predictor = ShotPredictor()

print("\n--- Debugging get_teams ---")
season = "2526"
print(f"Target Season: {season}")

# Check loaded data
if predictor.schedule is not None:
    print(f"Schedule loaded. Shape: {predictor.schedule.shape}")
    if 'season' in predictor.schedule.columns:
        print(f"Unique seasons in schedule: {predictor.schedule['season'].unique()}")
        print(f"Season column type: {predictor.schedule['season'].dtype}")

        # Test filtering logic manually
        df = predictor.schedule.copy()
        df_season_str = df['season'].astype(str).str.replace(r'\.0$', '', regex=True)
        target_season_str = str(season).replace('.0', '')
        print(f"First 5 formatted seasons: {df_season_str.head().tolist()}")
        print(f"Target formatted season: {target_season_str}")

        filtered = df[df_season_str == target_season_str]
        print(f"Rows after season filter: {len(filtered)}")
    else:
        print("No 'season' column in schedule.")
else:
    print("Schedule is None.")

print("\nCalling get_teams('2526')...")
teams = predictor.get_teams(season="2526")
print(f"Teams found: {len(teams)}")
print(f"Teams: {teams[:10]}...")
