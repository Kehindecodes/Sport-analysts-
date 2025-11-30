import pandas as pd
import os
import sys

# Import load_flattened_data from preprocessing_passes
sys.path.append(os.path.join(os.path.dirname(__file__)))
from preprocessing_passes import load_flattened_data

def debug_cols():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    team_pass_path = os.path.join(base_dir, "data", "raw", "team_passing_stats.csv")

    print(f"Loading {team_pass_path}...")
    df = load_flattened_data(team_pass_path)

    print("Columns:")
    print(df.columns.tolist())

    if 'Long_Att' in df.columns:
        print("Long_Att FOUND")
    else:
        print("Long_Att NOT FOUND")
        # Print columns containing 'Long'
        print("Columns with 'Long':", [c for c in df.columns if 'Long' in c])
        # Print columns containing 'Att'
        print("Columns with 'Att':", [c for c in df.columns if 'Att' in c])

if __name__ == "__main__":
    debug_cols()
