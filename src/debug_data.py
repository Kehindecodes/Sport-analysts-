import pandas as pd
import os

def debug_load():
    file_path = "data/raw/player_summary_stats.csv"
    print(f"File size: {os.path.getsize(file_path)} bytes")

    with open(file_path, 'r') as f:
        lines = f.readlines()
        print(f"Total lines: {len(lines)}")
        print("First 5 lines:")
        for i in range(5):
            print(lines[i].strip())

    try:
        df = pd.read_csv(file_path, header=[0, 1])
        print(f"DataFrame shape: {df.shape}")
        print("Columns:", df.columns[:5])
        print("Tail:", df.tail())
    except Exception as e:
        print(f"Error reading CSV: {e}")

    # Check team stats
    team_path = "data/raw/team_possession_stats.csv"
    if os.path.exists(team_path):
        df_team = pd.read_csv(team_path, header=[0, 1])
        print(f"Team Stats Shape: {df_team.shape}")

if __name__ == "__main__":
    debug_load()
