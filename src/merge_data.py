import pandas as pd
import os
import glob

def merge_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")

    # Files to merge
    files_to_merge = [
        "player_summary_stats.csv",
        "team_possession_stats.csv",
        "team_passing_stats.csv",
        "schedule.csv",
        "team_shooting_stats.csv",
        "team_passing_types_stats.csv"
    ]

    for filename in files_to_merge:
        print(f"Merging {filename}...")
        all_files = glob.glob(os.path.join(raw_data_dir, "*", filename))

        if not all_files:
            print(f"No files found for {filename}")
            continue

        dfs = []
        for f in all_files:
            try:
                df = pd.read_csv(f, low_memory=False)
                # Extract league from directory name
                # f is like .../data/raw/ENG_Premier_League/schedule.csv
                league_name = os.path.basename(os.path.dirname(f))
                # Clean up league name (ENG_Premier_League -> ENG-Premier League if needed, or just use as is)
                df['league'] = league_name
                dfs.append(df)
            except Exception as e:
                print(f"Error reading {f}: {e}")

        if dfs:
            merged_df = pd.concat(dfs, ignore_index=True)

            # Deduplicate
            # Use match_id if available, else all columns
            if 'game_id' in merged_df.columns:
                 merged_df = merged_df.drop_duplicates(subset=['game_id', 'team']) if 'team' in merged_df.columns else merged_df.drop_duplicates(subset=['game_id'])
            elif 'match_id' in merged_df.columns:
                 merged_df = merged_df.drop_duplicates(subset=['match_id', 'team']) if 'team' in merged_df.columns else merged_df.drop_duplicates(subset=['match_id'])
            else:
                 merged_df = merged_df.drop_duplicates()

            output_path = os.path.join(raw_data_dir, filename)
            merged_df.to_csv(output_path, index=False)
            print(f"Saved merged {filename} with {len(merged_df)} rows to {output_path}")
        else:
            print(f"No data to merge for {filename}")

if __name__ == "__main__":
    merge_data()
