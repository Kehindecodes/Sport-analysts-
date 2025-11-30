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
        # print(f"Season column type: {predictor.schedule['season'].dtype}") # Removed
        # Test filtering logic manually # Removed
        df = predictor.schedule.copy()
        df_season_str = df['season'].astype(str).str.replace(r'\.0$', '', regex=True)
        target_season_str = str(season).replace('.0', '')
        # print(f"First 5 formatted seasons: {df_season_str.head().tolist()}") # Removed
        # print(f"Target formatted season: {target_season_str}") # Removed
        filtered = df[df_season_str == target_season_str] # Modified
    else:
        print("No 'season' column in schedule. Using all data.") # Modified
        filtered = predictor.schedule.copy() # Added

    if 'league' in filtered.columns: # Added
        print(f"Unique leagues in schedule: {filtered['league'].unique()}") # Modified
        pl_data = filtered[filtered['league'] == 'ENG_Premier_League'] # Modified
        print(f"Premier League rows: {len(pl_data)}") # Modified
        if not pl_data.empty: # Added
             print(f"PL Teams: {pd.concat([pl_data['home_team'], pl_data['away_team']]).unique()}") # Added
    else: # Added
        print("No 'league' column in schedule.") # Added

    print("\nCalling get_teams(league='ENG_Premier_League')...") # Added
    teams = predictor.get_teams(season="2526", league="ENG_Premier_League") # Added
    print(f"PL Teams found: {len(teams)}") # Added
    print(f"PL Teams: {teams[:10]}...") # Added
else:
    print("Schedule is None.")

print("\nCalling get_teams('2526')...")
teams = predictor.get_teams(season="2526")
print(f"Teams found: {len(teams)}")
print(f"Teams: {teams[:10]}...")
