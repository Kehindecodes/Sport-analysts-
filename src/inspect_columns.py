import pandas as pd
import os

def inspect_columns():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Check one league file
    path = os.path.join(base_dir, "data", "raw", "ENG_Premier_League", "team_shooting_stats.csv")

    if not os.path.exists(path):
        print(f"File not found: {path}")
        return

    print(f"Inspecting {path}")
    df = pd.read_csv(path, header=[0, 1])

    print("Raw Columns (MultiIndex):")
    print(df.columns.tolist()[:20]) # Print first 20

    # Simulate flattening
    new_columns = []
    for col in df.columns:
        c0, c1 = col
        if "Unnamed" in str(c0): c0 = ""
        if "Unnamed" in str(c1): c1 = ""

        col_name = ""
        if c0 and c1: col_name = f"{c0}_{c1}"
        elif c1: col_name = c1
        elif c0: col_name = c0
        else: col_name = "Unknown"
        new_columns.append(col_name)

    print("\nFlattened Columns:")
    print(new_columns)

    df.columns = new_columns
    print("\nFirst 5 rows:")
    print(df.head().to_string())

if __name__ == "__main__":
    inspect_columns()
