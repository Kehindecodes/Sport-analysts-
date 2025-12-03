import pandas as pd
import os

def inspect_possession():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Check La Liga as it was problematic
    path = os.path.join(base_dir, "data", "raw", "ESP_La_Liga", "team_possession_stats.csv")

    print(f"Reading {path}")
    if os.path.exists(path):
        try:
            df = pd.read_csv(path, header=[0, 1])
            print("Raw Columns (first 20):")
            print(df.columns.tolist()[:20])

            # Check for malformed header
            is_malformed = False
            for col in df.columns[:5]:
                if isinstance(col, tuple) and len(col) > 1:
                    val = str(col[1])
                    if col[0] == 'season' and val.isdigit() and len(val) == 4:
                        is_malformed = True
                        break

            if is_malformed:
                print("Detected malformed header (data in header row).")
                df = pd.read_csv(path, header=0)
                print("Reloaded with header=0. Columns:")
                print(df.columns.tolist()[:20])

        except Exception as e:
            print(f"Error: {e}")
    else:
        print("File not found.")

if __name__ == "__main__":
    inspect_possession()
