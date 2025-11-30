import pandas as pd
import os

try:
    df = pd.read_csv("data/processed/training_data_corners.csv")
    if 'league' in df.columns:
        print(f"Leagues found: {df['league'].unique()}")
    else:
        print("Column 'league' not found in training_data_corners.csv")

    print(f"Total rows: {len(df)}")
except Exception as e:
    print(f"Error: {e}")
