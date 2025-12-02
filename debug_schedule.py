import pandas as pd
from datetime import date
import os

base_dir = os.getcwd()
schedule_path = os.path.join(base_dir, "data", "raw", "schedule.csv")

print(f"Checking schedule at: {schedule_path}")
if not os.path.exists(schedule_path):
    print("Schedule file not found!")
    exit()

schedule_df = pd.read_csv(schedule_path)
print(f"Total rows: {len(schedule_df)}")
print(f"Date column type: {schedule_df['date'].dtype}")

schedule_df['date'] = pd.to_datetime(schedule_df['date']).dt.date
today = date(2025, 12, 2) # Hardcoded to match user's "today"
print(f"Looking for matches on: {today}")

day_matches = schedule_df[schedule_df['date'] == today]
print(f"Matches found: {len(day_matches)}")

if not day_matches.empty:
    print(day_matches[['date', 'home_team', 'away_team', 'league']].head())
else:
    print("No matches found. Checking surrounding dates...")
    print(schedule_df['date'].value_counts().sort_index().loc[date(2025, 11, 30):date(2025, 12, 5)])
