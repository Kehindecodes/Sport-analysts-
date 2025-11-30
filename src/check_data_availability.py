import pandas as pd
import os

def check_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    schedule_path = os.path.join(base_dir, "data", "raw", "schedule.csv")

    if not os.path.exists(schedule_path):
        print("schedule.csv not found.")
        return

    df = pd.read_csv(schedule_path)
    print("Columns:", df.columns.tolist())

    if 'league' in df.columns:
        print("\nLeagues found:")
        print(df['league'].value_counts())

        # Check recent dates per league
        print("\nLatest date per league:")
        print(df.groupby('league')['date'].max())
    else:
        print("No 'league' column found.")

    # Check for xG columns
    if 'home_xg' in df.columns:
        print("\nxG data availability (non-null count):")
        print(df.groupby('league')['home_xg'].count())
    else:
        print("No 'home_xg' column found.")

if __name__ == "__main__":
    check_data()
