import soccerdata
import pandas as pd
import os
import time
import logging
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_data_for_league(league, seasons=None):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Create league-specific directory to avoid write conflicts
    league_safe_name = league.replace(" ", "_").replace("-", "_")
    raw_data_dir = os.path.join(base_dir, "data", "raw", league_safe_name)
    os.makedirs(raw_data_dir, exist_ok=True)

    if seasons is None:
        seasons = ["2122", "2223", "2324", "2425", "2526"]

    # File paths (league specific)
    player_stats_path = os.path.join(raw_data_dir, "player_summary_stats.csv")
    team_poss_path = os.path.join(raw_data_dir, "team_possession_stats.csv")
    team_pass_path = os.path.join(raw_data_dir, "team_passing_stats.csv")
    schedule_path = os.path.join(raw_data_dir, "schedule.csv")

    for season in seasons:
        logging.info(f"Starting fetch for {league} - Season {season}...")

        try:
            fbref = soccerdata.FBref(leagues=[league], seasons=[season])

            # 1. Schedule
            # 1. Schedule
            logging.info("Fetching schedule...")
            schedule = fbref.read_schedule()
            if not schedule.empty:
                # Deduplication Logic for Schedule
                # Schedule doesn't have 'season' column in the file (saved with index=False), so we filter by date.
                # Season 25/26 starts around Aug 2025.
                # If we are fetching 2526, we remove all entries after 2025-07-01.

                if os.path.exists(schedule_path):
                    try:
                        existing_schedule = pd.read_csv(schedule_path)
                        if 'date' in existing_schedule.columns:
                            existing_schedule['date'] = pd.to_datetime(existing_schedule['date'], errors='coerce')

                            if season == "2526":
                                cutoff_date = pd.Timestamp("2025-07-01")
                                existing_schedule = existing_schedule[existing_schedule['date'] < cutoff_date]
                            elif season == "2425":
                                start_date = pd.Timestamp("2024-07-01")
                                end_date = pd.Timestamp("2025-07-01")
                                existing_schedule = existing_schedule[~((existing_schedule['date'] >= start_date) & (existing_schedule['date'] < end_date))]

                            # Save the filtered existing schedule (overwrite)
                            existing_schedule.to_csv(schedule_path, index=False)
                            logging.info(f"Removed old data for {season} from schedule.")
                    except Exception as e:
                        logging.warning(f"Could not deduplicate schedule: {e}")

                # Now append the new data
                schedule.to_csv(schedule_path, mode='a', header=not os.path.exists(schedule_path), index=False)
                logging.info(f"Saved {len(schedule)} schedule rows.")

            # 2. Team Stats
            logging.info("Fetching team possession...")
            try:
                poss = fbref.read_team_match_stats(stat_type="possession")
                if not poss.empty:
                    # Deduplication for Stats (MultiIndex / Header rows)
                    # We assume the file has 3 header rows and 'season' is in the 3rd row (index 2)
                    if os.path.exists(team_poss_path):
                        try:
                            # Read with header 2 to get the column names like 'season'
                            # Note: This is tricky with MultiIndex headers.
                            # But we know 'season' is one of the columns if we read correctly.
                            # Let's read as text to be safe? No, pandas is better.
                            # The file has 3 header rows.
                            # If we read with header=[0,1,2], we get MultiIndex columns.
                            # One of the levels should be 'season'.

                            # Simpler approach: Read the file, identify rows belonging to this season, drop them.
                            # But reading the whole file might be slow/complex with headers.

                            # Let's try to read just the 'season' column?
                            # It's usually the 2nd column.

                            # Actually, if we are in "update mode" (fetching 2526), we can just:
                            # 1. Read all lines.
                            # 2. Filter out lines that contain ",2526," (if season is 2526).
                            # This is a robust text-based approach.

                            with open(team_poss_path, 'r') as f:
                                lines = f.readlines()

                            # Keep headers (first 3 lines)
                            headers = lines[:3]
                            data_lines = lines[3:]

                            # Filter data lines
                            # Season is usually the 2nd column: league,season,...
                            # So we check if the line starts with "...,2526,..."
                            # Regex or split.
                            filtered_lines = []
                            season_str = f",{season},"
                            for line in data_lines:
                                if season_str not in line:
                                    filtered_lines.append(line)

                            # Write back
                            with open(team_poss_path, 'w') as f:
                                f.writelines(headers + filtered_lines)
                            logging.info(f"Removed old data for {season} from possession stats.")

                        except Exception as e:
                            logging.warning(f"Could not deduplicate possession stats: {e}")

                    if os.path.exists(team_poss_path):
                        poss.to_csv(team_poss_path, mode='a', header=False)
                    else:
                        poss.to_csv(team_poss_path)
                    logging.info(f"Saved {len(poss)} possession rows.")
            except Exception as e:
                logging.error(f"Error fetching possession: {e}")

            logging.info("Fetching team passing...")
            try:
                passing = fbref.read_team_match_stats(stat_type="passing")
                if not passing.empty:
                    if os.path.exists(team_pass_path):
                        try:
                            with open(team_pass_path, 'r') as f:
                                lines = f.readlines()
                            headers = lines[:3]
                            data_lines = lines[3:]
                            filtered_lines = []
                            season_str = f",{season},"
                            for line in data_lines:
                                if season_str not in line:
                                    filtered_lines.append(line)
                            with open(team_pass_path, 'w') as f:
                                f.writelines(headers + filtered_lines)
                            logging.info(f"Removed old data for {season} from passing stats.")
                        except Exception as e:
                            logging.warning(f"Could not deduplicate passing stats: {e}")

                    if os.path.exists(team_pass_path):
                        passing.to_csv(team_pass_path, mode='a', header=False, index=False)
                    else:
                        passing.to_csv(team_pass_path, index=False)
                    logging.info(f"Saved {len(passing)} passing rows.")
            except Exception as e:
                logging.error(f"Error fetching passing: {e}")

            # 3. Player Stats (Only 25/26)
            if season == "2526":
                logging.info("Fetching player summary stats...")
                try:
                    player_stats = fbref.read_player_match_stats(stat_type="summary")
                    if not player_stats.empty:
                        if os.path.exists(player_stats_path):
                            try:
                                with open(player_stats_path, 'r') as f:
                                    lines = f.readlines()
                                headers = lines[:3]
                                data_lines = lines[3:]
                                filtered_lines = []
                                season_str = f",{season},"
                                for line in data_lines:
                                    if season_str not in line:
                                        filtered_lines.append(line)
                                with open(player_stats_path, 'w') as f:
                                    f.writelines(headers + filtered_lines)
                                logging.info(f"Removed old data for {season} from player stats.")
                            except Exception as e:
                                logging.warning(f"Could not deduplicate player stats: {e}")

                        if os.path.exists(player_stats_path):
                            player_stats.to_csv(player_stats_path, mode='a', header=False)
                        else:
                            player_stats.to_csv(player_stats_path)
                        logging.info(f"Saved {len(player_stats)} player stats rows.")
                except Exception as e:
                    logging.error(f"Error fetching player stats: {e}")
            else:
                logging.info(f"Skipping player stats for {season} (only fetching 2526).")

            logging.info(f"Completed {league} - {season}.")
            time.sleep(2)

        except Exception as e:
            logging.error(f"Critical error for {league} - {season}: {e}")
            continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--league", type=str, required=True, help="League to fetch (e.g., 'ENG-Premier League')")
    args = parser.parse_args()

    fetch_data_for_league(args.league)
