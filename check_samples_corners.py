import pandas as pd
import os

def check_samples():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_corners.csv")

    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return

    df = pd.read_csv(data_path)
    if 'league' not in df.columns:
        print("Column 'league' not found.")
        return

    leagues = df['league'].unique()
    print(f"Found {len(leagues)} leagues: {leagues}")

    for league in leagues:
        print(f"\n--- Sample for {league} ---")
        sample = df[df['league'] == league].iloc[-1] # Get last (most recent?)
        print(sample[['date', 'team', 'opponent', 'team_corners', 'team_corners_last5']])

if __name__ == "__main__":
    check_samples()
