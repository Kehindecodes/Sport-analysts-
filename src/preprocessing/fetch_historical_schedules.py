"""
Fetch historical schedule data for multiple seasons to enable full Elo calculation.
"""

import soccerdata as sd
import pandas as pd
import os
import time

def fetch_historical_schedules():
    """Fetch schedule data for all leagues and seasons needed for training data."""

    print("=" * 60)
    print("FETCHING HISTORICAL SCHEDULE DATA")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    leagues_config = {
        'ENG-Premier League': 'ENG_Premier_League',
        # 'ESP-La Liga': 'ESP_La_Liga',
        # 'FRA-Ligue 1': 'FRA_Ligue_1',
        # 'GER-Bundesliga': 'GER_Bundesliga',
        # 'ITA-Serie A': 'ITA_Serie_A'
    }

    # Seasons needed to cover training data (2021-2025)
    seasons = ['2122', '2223', '2324', '2425', '2526']

    all_schedules = []

    for league_key, league_folder in leagues_config.items():
        print(f"\nFetching {league_key} for seasons {seasons}...")

        try:
            fbref = sd.FBref(leagues=league_key, seasons=seasons)
            schedule = fbref.read_schedule()

            # Reset index if multi-index
            if isinstance(schedule.index, pd.MultiIndex):
                schedule = schedule.reset_index()

            schedule['league'] = league_folder
            all_schedules.append(schedule)

            print(f"  ✓ Fetched {len(schedule)} matches")

            # Rate limiting to avoid being blocked
            time.sleep(2)

        except Exception as e:
            print(f"  ✗ Error fetching {league_key}: {e}")

    if not all_schedules:
        print("No schedules fetched!")
        return None

    # Combine all schedules
    combined = pd.concat(all_schedules, ignore_index=True)
    print(f"\nTotal historical matches: {len(combined)}")

    # Standardize column names
    column_mapping = {
        'date': 'date',
        'home_team': 'Home_Team',
        'away_team': 'Away_Team',
        'score': 'score',
        'home_xg': 'home_xg',
        'away_xg': 'away_xg'
    }

    # Rename columns that exist
    for old, new in column_mapping.items():
        if old in combined.columns and old != new:
            combined = combined.rename(columns={old: new})

    # Save combined historical schedule
    output_path = os.path.join(base_dir, "data", "processed", "historical_schedules.csv")
    combined.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")

    # Show season distribution
    if 'season' in combined.columns:
        print("\nMatches per season:")
        print(combined['season'].value_counts().sort_index())

    return combined


if __name__ == "__main__":
    fetch_historical_schedules()
