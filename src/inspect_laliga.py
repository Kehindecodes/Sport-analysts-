import pandas as pd
import os

def inspect_laliga():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base_dir, "data", "raw", "ESP_La_Liga", "team_shooting_stats.csv")

    print(f"Reading {path}")
    try:
        df = pd.read_csv(path, header=[0, 1])
        print("Raw Columns (first 20):")
        print(df.columns.tolist()[:20])

        # Check values in first few rows to identify team column
        print("\nFirst 5 rows (first 5 cols):")
        print(df.iloc[:5, :5])
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    inspect_laliga()
