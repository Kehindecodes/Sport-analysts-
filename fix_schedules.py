import os
import pandas as pd
import re

def fix_schedule(file_path):
    print(f"Repairing {file_path}...")
    if not os.path.exists(file_path):
        print("  File not found.")
        return

    # Standard header we expect
    standard_header = [
        "week", "day", "date", "time", "home_team", "home_xg", "score",
        "away_xg", "away_team", "attendance", "venue", "referee",
        "match_report", "notes", "game_id"
    ]

    try:
        # Read the entire file without header to handle corruption manually
        df = pd.read_csv(file_path, header=None, on_bad_lines='skip')

        # Heuristic: Find a row that looks like data (has a date at a certain position)
        # We'll look for the first row where index 2 (or index 5? no, index 2 usually)
        # matches a date pattern YYYY-MM-DD

        date_pattern = re.compile(r'\d{4}-\d{2}-\d{2}')

        start_row = -1
        correct_date_col = -1

        for i, row in df.iterrows():
            row_str = [str(x) for x in row]
            # Try index 2 (standard)
            if len(row_str) > 2 and date_pattern.match(row_str[2]):
                start_row = i
                correct_date_col = 2
                break
            # Try index 5 (if shifted)
            if len(row_str) > 5 and date_pattern.match(row_str[5]):
                start_row = i
                correct_date_col = 5
                break

        if start_row == -1:
            print("  Could not find valid data row with a date.")
            return

        print(f"  Valid data starting at row {start_row}, date at column {correct_date_col}")

        # Slice from start_row
        df_clean = df.iloc[start_row:].copy()

        # If date was at index 5, we need to shift left by 3
        if correct_date_col == 5:
             print("  Shifting data left by 3 columns...")
             df_clean = df_clean.iloc[:, 3:]

        # Keep only the first 15 columns
        df_clean = df_clean.iloc[:, :15]

        # Ensure we have exactly 15 columns, pad with empty if needed
        while df_clean.shape[1] < 15:
            df_clean[df_clean.shape[1]] = ""

        df_clean.columns = standard_header

        # Final safety: drop rows where date is obviously not a date (handles nested garbage)
        df_clean['date_valid'] = df_clean['date'].astype(str).apply(lambda x: bool(date_pattern.match(x)))
        df_clean = df_clean[df_clean['date_valid']].drop(columns=['date_valid'])

        df_clean.to_csv(file_path, index=False)
        print(f"  Success: Fixed {len(df_clean)} rows.")

    except Exception as e:
        print(f"  Error fixing file: {e}")

if __name__ == "__main__":
    # We must RE-DO the fix because my previous run corrupted them further (specifically Serie A)
    # I will rely on the fact that the data rows are still there, just shifted or garbage-prefixed.
    leagues = [
        "src/data/raw/ENG_Premier_League/schedule.csv",
        "src/data/raw/FRA_Ligue_1/schedule.csv",
        "src/data/raw/GER_Bundesliga/schedule.csv",
        "src/data/raw/ITA_Serie_A/schedule.csv",
        "src/data/raw/ESP_La_Liga/schedule.csv"
    ]

    for l in leagues:
        fix_schedule(l)
