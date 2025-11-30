import pandas as pd
import os

def check_dates():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    schedule_path = os.path.join(base_dir, "data", "raw", "schedule.csv")

    df = pd.read_csv(schedule_path)
    ligue1 = df[df['league'] == 'FRA_Ligue_1']

    print("Ligue 1 dates sample:")
    print(ligue1['date'].unique()[:20])

    # Check for non-date values
    # Assuming format YYYY-MM-DD
    invalid_dates = ligue1[~ligue1['date'].str.match(r'^\d{4}-\d{2}-\d{2}$', na=False)]
    if not invalid_dates.empty:
        print("\nInvalid dates found:")
        print(invalid_dates[['date', 'home_team', 'away_team']].head())
    else:
        print("\nNo invalid dates found via regex.")

if __name__ == "__main__":
    check_dates()
