
import pandas as pd
import os
import glob

def merge_local_schedules():
    print("=" * 60)
    print("MERGING LOCAL 25/26 SCHEDULES")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(base_dir, "data", "processed")
    raw_dir = os.path.join(base_dir, "data", "raw")

    historical_path = os.path.join(processed_dir, "historical_schedules.csv")

    # Load existing historical data
    if os.path.exists(historical_path):
        df_hist = pd.read_csv(historical_path)
        print(f"Loaded {len(df_hist)} historical matches from {historical_path}")
        # Remove 25/26 season if partially present to avoid dupes?
        # Actually safer to append and drop duplicates based on date/teams
    else:
        print("Historical schedules not found!")
        return

    # Map Folder Name -> League Name in historical_schedules
    league_map = {
        'ENG_Premier_League': 'ENG_Premier_League',
        'ESP_La_Liga': 'ESP_La_Liga',
        'FRA_Ligue_1': 'FRA_Ligue_1',
        'GER_Bundesliga': 'GER_Bundesliga',
        'ITA_Serie_A': 'ITA_Serie_A'
    }

    new_matches = []

    for folder_name, league_name in league_map.items():
        schedule_path = os.path.join(raw_dir, folder_name, "schedule.csv")

        if os.path.exists(schedule_path):
            print(f"Processing {schedule_path}...")
            df_local = pd.read_csv(schedule_path)

            # Filter for 25/26 season (Starts Aug 2025)
            df_local['date'] = pd.to_datetime(df_local['date'])
            df_season = df_local[df_local['date'] >= '2025-07-01'].copy()

            print(f"  Found {len(df_season)} matches for 25/26 season.")

            # Add metadata
            df_season['league'] = league_name
            df_season['season'] = '2526'

            # Rename columns to match historical_schedules
            # Local: home_team, away_team
            # Hist: Home_Team, Away_Team

            rename_map = {
                'home_team': 'Home_Team',
                'away_team': 'Away_Team'
            }
            df_season = df_season.rename(columns=rename_map)

            new_matches.append(df_season)
        else:
            print(f"  Warning: {schedule_path} not found.")

    if not new_matches:
        print("No new matches found.")
        return

    # Concatenate
    df_new = pd.concat(new_matches, ignore_index=True)

    # Combine with historical
    # Ensure columns match
    common_cols = list(set(df_hist.columns) & set(df_new.columns))

    # We want to keep all historical columns, filling missing in new with NaN
    df_combined = pd.concat([df_hist, df_new], ignore_index=True)

    # Drop duplicates (same date, same home team)
    before_dedupe = len(df_combined)
    df_combined = df_combined.drop_duplicates(subset=['date', 'Home_Team', 'Away_Team'], keep='last')
    after_dedupe = len(df_combined)

    print(f"\nMerged {len(df_new)} new matches.")
    print(f"Total Matches: {after_dedupe} (Removed {before_dedupe - after_dedupe} duplicates)")

    # Save
    df_combined.to_csv(historical_path, index=False)
    print(f"Saved updated historical schedules to {historical_path}")

if __name__ == "__main__":
    merge_local_schedules()
