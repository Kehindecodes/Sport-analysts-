import pandas as pd
import os

def check_duplicates():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_data_dir = os.path.join(base_dir, "data", "raw")
    schedule_path = os.path.join(raw_data_dir, "schedule.csv")

    schedule = pd.read_csv(schedule_path)
    schedule = schedule[schedule['score'].notna()]
    schedule['date'] = pd.to_datetime(schedule['date'], errors='coerce')
    schedule = schedule.dropna(subset=['date'])

    print(f"Schedule rows: {len(schedule)}")

    # Check duplicates in schedule keys
    dup_home = schedule.duplicated(subset=['date', 'home_team']).sum()
    dup_away = schedule.duplicated(subset=['date', 'away_team']).sum()

    print(f"Duplicates in [date, home_team]: {dup_home}")
    print(f"Duplicates in [date, away_team]: {dup_away}")

    if dup_home > 0:
        print(schedule[schedule.duplicated(subset=['date', 'home_team'], keep=False)].head())

    # Check stats files
    shooting_path = os.path.join(raw_data_dir, "team_shooting_stats.csv")
    if os.path.exists(shooting_path):
        shooting = pd.read_csv(shooting_path, low_memory=False)
        if 'Standard.2' in shooting.columns: shooting = shooting.rename(columns={'Unnamed: 2': 'team', 'Standard.2': 'SoT'})
        elif 'Standard.4' in shooting.columns: shooting = shooting.rename(columns={'Unnamed: 2': 'team', 'Standard.4': 'SoT'})

        if 'date' in shooting.columns and 'team' in shooting.columns:
            shooting = shooting[shooting['team'] != 'team']
            shooting['date'] = pd.to_datetime(shooting['date'], errors='coerce')
            dup_shoot = shooting.duplicated(subset=['date', 'team']).sum()
            print(f"Duplicates in shooting [date, team]: {dup_shoot}")

    passing_path = os.path.join(raw_data_dir, "team_passing_types_stats.csv")
    if os.path.exists(passing_path):
        passing = pd.read_csv(passing_path, low_memory=False)
        passing = passing.rename(columns={'Unnamed: 2': 'team'})

        if 'date' in passing.columns and 'team' in passing.columns:
            passing = passing[passing['team'] != 'team']
            passing['date'] = pd.to_datetime(passing['date'], errors='coerce')
            dup_pass = passing.duplicated(subset=['date', 'team']).sum()
            print(f"Duplicates in passing_types [date, team]: {dup_pass}")

if __name__ == "__main__":
    check_duplicates()
