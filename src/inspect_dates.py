import pandas as pd
import os

def inspect_dates():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    leagues = ["ENG_Premier_League", "ESP_La_Liga"]

    for league in leagues:
        print(f"\n--- {league} ---")
        schedule_path = os.path.join(base_dir, "data", "raw", league, "schedule.csv")
        stats_path = os.path.join(base_dir, "data", "raw", league, "team_shooting_stats.csv")

        if os.path.exists(schedule_path):
            try:
                df = pd.read_csv(schedule_path, on_bad_lines='skip')
                dates = pd.to_datetime(df['date'], errors='coerce').dropna()
                print(f"Schedule Dates: {dates.min()} to {dates.max()} (Count: {len(dates)})")
            except Exception as e:
                print(f"Error reading schedule: {e}")

        if os.path.exists(stats_path):
            try:
                # Handle La Liga malformed header
                df = pd.read_csv(stats_path, header=[0, 1])
                is_malformed = False
                for col in df.columns[:5]:
                    if isinstance(col, tuple) and len(col) > 1:
                        val = str(col[1])
                        if col[0] == 'season' and val.isdigit() and len(val) == 4:
                            is_malformed = True
                            break
                if is_malformed:
                    df = pd.read_csv(stats_path, header=0)

                # Check if we need to skip rows (EPL case)
                # EPL raw file starts with empty rows.
                if 'date' not in df.columns:
                     # Try reading with header=2
                     df = pd.read_csv(stats_path, header=2)

                # Find date column
                if 'date' in df.columns:
                    dates = pd.to_datetime(df['date'], errors='coerce').dropna()
                    print(f"Stats Dates:    {dates.min()} to {dates.max()} (Count: {len(dates)})")
                else:
                    print("Date column not found in stats")
            except Exception as e:
                print(f"Error reading stats: {e}")

if __name__ == "__main__":
    inspect_dates()
