import pandas as pd
import os

def inspect_problematic_files():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 1. Inspect La Liga Team Stats
    laliga_path = os.path.join(base_dir, "data", "raw", "ESP_La_Liga", "team_shooting_stats.csv")
    print(f"\n--- Inspecting La Liga Team Stats: {laliga_path} ---")
    if os.path.exists(laliga_path):
        try:
            df = pd.read_csv(laliga_path, header=[0, 1])
            print("Columns (MultiIndex):")
            print(df.columns.tolist()[:10])

            # Check for 'team' in flattened columns
            new_columns = []
            for col in df.columns:
                c0, c1 = col
                if "Unnamed" in str(c0): c0 = ""
                if "Unnamed" in str(c1): c1 = ""
                col_name = f"{c0}_{c1}" if c0 and c1 else (c1 or c0 or "Unknown")
                new_columns.append(col_name)

            print("Flattened Columns:")
            print(new_columns)

        except Exception as e:
            print(f"Error reading La Liga stats: {e}")
    else:
        print("La Liga stats file not found.")

    # 2. Inspect Serie A Schedule
    seriea_path = os.path.join(base_dir, "data", "raw", "ITA_Serie_A", "schedule.csv")
    print(f"\n--- Inspecting Serie A Schedule: {seriea_path} ---")
    if os.path.exists(seriea_path):
        try:
            # Try reading with error_bad_lines=False (or on_bad_lines='warn' in newer pandas)
            df = pd.read_csv(seriea_path, on_bad_lines='warn')
            print("Successfully read Serie A schedule with on_bad_lines='warn'")
            print(f"Shape: {df.shape}")
            print(df.head())
        except Exception as e:
            print(f"Error reading Serie A schedule: {e}")

            # Read raw lines to see the bad line
            with open(seriea_path, 'r') as f:
                lines = f.readlines()
                print(f"Total lines: {len(lines)}")
                if len(lines) > 380:
                    print(f"Line 382: {lines[381]}") # 0-indexed
    else:
        print("Serie A schedule file not found.")

if __name__ == "__main__":
    inspect_problematic_files()
