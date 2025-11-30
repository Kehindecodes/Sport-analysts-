import pandas as pd
import os

def fix_headers():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")
    missing_dir = os.path.join(raw_dir, "missing_data")

    files_to_fix = [
        ("player_summary_stats.csv", "player_summary_stats_2526.csv"),
        ("team_possession_stats.csv", "team_possession_stats_2526.csv"),
        ("team_passing_stats.csv", "team_passing_stats_2526.csv"),
        ("team_shooting_stats.csv", "team_shooting_stats_2526.csv")
    ]

    for main_file, reference_file in files_to_fix:
        main_path = os.path.join(raw_dir, main_file)
        ref_path = os.path.join(missing_dir, reference_file)

        if not os.path.exists(main_path) or not os.path.exists(ref_path):
            print(f"Skipping {main_file} (files not found)")
            continue

        print(f"Fixing {main_file}...")

        # Read reference file to get correct columns (MultiIndex)
        try:
            ref_df = pd.read_csv(ref_path, header=[0, 1])
            correct_columns = ref_df.columns
        except Exception as e:
            print(f"Error reading reference {reference_file}: {e}")
            continue

        # Read corrupted main file
        # It has 1 header row which is a mix of top level and Unnamed
        # We read with header=0
        try:
            # We need to read it without header to preserve data if we are unsure?
            # No, we know row 0 is the corrupted header.
            main_df = pd.read_csv(main_path, header=0, low_memory=False)
        except Exception as e:
            print(f"Error reading main {main_file}: {e}")
            continue

        # Check if column counts match
        if len(main_df.columns) != len(correct_columns):
            print(f"Column count mismatch for {main_file}: Main={len(main_df.columns)}, Ref={len(correct_columns)}")
            # If mismatch, maybe index columns are handled differently?
            # Ref has index columns in the file but read_csv with header=[0,1] might put them in columns if not specified index_col
            # Let's see.
            # Ref file has: ,,,,,jersey_number...
            # read_csv header=[0,1] will likely name the first few columns "Unnamed: 0_level_0", "Unnamed: 0_level_1" etc.
            # Main file has: Unnamed: 0, ...
            # They should match in count.
            pass

        if len(main_df.columns) == len(correct_columns):
            # Assign correct columns
            main_df.columns = correct_columns

            # Now we need to save it correctly.
            # But wait, the main_df has the index columns as data columns now.
            # We should probably set the index if we want to match the structure exactly?
            # Or just save with index=False (since index is in columns) but with MultiIndex header?
            # to_csv with MultiIndex columns writes 2 header rows.

            main_df.to_csv(main_path, index=False)
            print(f"Fixed {main_file}")
        else:
            print(f"Could not fix {main_file} due to shape mismatch.")

if __name__ == "__main__":
    fix_headers()
