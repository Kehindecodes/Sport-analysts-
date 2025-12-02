import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def merge_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")
    missing_dir = os.path.join(raw_dir, "missing_data")

    files_to_merge = [
        ("schedule.csv", "schedule_2526.csv"),
        ("player_summary_stats.csv", "player_summary_stats_2526.csv"),
        ("team_possession_stats.csv", "team_possession_stats_2526.csv"),
        ("team_passing_stats.csv", "team_passing_stats_2526.csv"),
        ("team_shooting_stats.csv", "team_shooting_stats_2526.csv"),
        ("team_passing_types_stats.csv", "team_passing_types_stats_2526.csv")
    ]

    for main_file, new_file in files_to_merge:
        main_path = os.path.join(raw_dir, main_file)
        new_path = os.path.join(missing_dir, new_file)

        if not os.path.exists(new_path):
            logging.warning(f"New file {new_file} not found. Skipping.")
            continue

        logging.info(f"Merging {new_file} into {main_file}...")

        try:
            # Read new data
            # Assuming new data was saved with to_csv (so it has header)
            new_df = pd.read_csv(new_path)

            if os.path.exists(main_path):
                # Read main data
                # We need to handle potential header differences or MultiIndex
                # Let's assume simple append for now, but check columns
                main_df = pd.read_csv(main_path)

                # Align columns?
                # If columns mismatch, pandas concat will introduce NaNs.
                # We should probably just concat.

                merged_df = pd.concat([main_df, new_df], ignore_index=True)

                # Drop duplicates?
                # For schedule: game_id
                # For stats: game_id + player/team

                if 'game_id' in merged_df.columns:
                    before = len(merged_df)
                    merged_df = merged_df.drop_duplicates(subset=['game_id'], keep='last')
                    after = len(merged_df)
                    logging.info(f"Dropped {before - after} duplicates based on game_id.")

                # Save
                merged_df.to_csv(main_path, index=False)
                logging.info(f"Updated {main_file}. Total rows: {len(merged_df)}")

            else:
                # If main file doesn't exist, just move/copy
                new_df.to_csv(main_path, index=False)
                logging.info(f"Created {main_file} from {new_file}.")

        except Exception as e:
            logging.error(f"Error merging {main_file}: {e}")

if __name__ == "__main__":
    merge_data()
