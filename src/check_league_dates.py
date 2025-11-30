import pandas as pd
import os

def check_league_dates():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    schedule_path = os.path.join(base_dir, "data", "raw", "schedule.csv")

    if not os.path.exists(schedule_path):
        print("schedule.csv not found.")
        return

    df = pd.read_csv(schedule_path)

    # Filter for valid dates
    df = df[df['date'].str.match(r'^\d{4}-\d{2}-\d{2}$', na=False)]
    df['date'] = pd.to_datetime(df['date'])

    print("Latest match date per league:")
    print(df.groupby('league')['date'].max())

    print("\nRow count per league (valid dates):")
    print(df['league'].value_counts())

if __name__ == "__main__":
    check_league_dates()
