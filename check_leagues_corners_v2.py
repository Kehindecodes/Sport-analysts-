import pandas as pd
import os

def check_leagues():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_corners.csv")

    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return

    df = pd.read_csv(data_path)
    if 'league' not in df.columns:
        print("Column 'league' not found.")
        return

    print("Leagues found in training_data_corners.csv:")
    print(df['league'].value_counts())

if __name__ == "__main__":
    check_leagues()
