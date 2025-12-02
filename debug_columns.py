import pandas as pd

def inspect_data():
    shooting = pd.read_csv('data/raw/team_shooting_stats.csv', low_memory=False)
    passing_types = pd.read_csv('data/raw/team_passing_types_stats.csv', low_memory=False)

    print("--- Shooting Stats ---")
    if 'Standard.2' in shooting.columns:
        print("Standard.2 (SoT) sample:")
        print(shooting['Standard.2'].head())
    if 'Standard.4' in shooting.columns:
        print("Standard.4 (Current Wrong SoT) sample:")
        print(shooting['Standard.4'].head())

    print("\n--- Passing Types Stats ---")
    if 'Pass Types.7' in passing_types.columns:
        print("Pass Types.7 (CK) sample:")
        print(passing_types['Pass Types.7'].head())
        print("Non-zero count:", pd.to_numeric(passing_types['Pass Types.7'], errors='coerce').fillna(0).astype(bool).sum())

    if 'Pass Types.5' in passing_types.columns:
        print("Pass Types.5 (Crs) sample:")
        print(passing_types['Pass Types.5'].head())

if __name__ == "__main__":
    inspect_data()
