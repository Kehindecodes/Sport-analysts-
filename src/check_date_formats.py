import pandas as pd
import os

def check_date_formats():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    schedule_path = os.path.join(base_dir, "data", "raw", "schedule.csv")

    df = pd.read_csv(schedule_path)
    print(f"Total rows: {len(df)}")

    # Check for valid YYYY-MM-DD
    valid = df[df['date'].str.match(r'^\d{4}-\d{2}-\d{2}$', na=False)]
    print(f"Valid YYYY-MM-DD rows: {len(valid)}")

    # Check for other formats
    invalid = df[~df['date'].str.match(r'^\d{4}-\d{2}-\d{2}$', na=False)]
    print(f"Invalid rows: {len(invalid)}")

    if not invalid.empty:
        print("\nSample invalid dates:")
        print(invalid['date'].unique()[:20])

if __name__ == "__main__":
    check_date_formats()
