import soccerdata
import pandas as pd
import os
import time
import logging
import argparse
from fetchers.utils import prepare_for_csv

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
                    poss = prepare_for_csv(poss)

                    if os.path.exists(team_poss_path):
                        existing_poss = pd.read_csv(team_poss_path, low_memory=False)
                        # Remove rows from this season before appending
                        season_str = season
                        if 'season' in existing_poss.columns:
                            existing_poss = existing_poss[existing_poss['season'].astype(str) != season_str]
                        poss = pd.concat([existing_poss, poss], ignore_index=True)

                    poss.to_csv(team_poss_path, index=False)
                    logging.info(f"Saved {len(poss)} possession rows.")
            except Exception as e:
                logging.error(f"Error fetching possession: {e}")

            logging.info("Fetching team passing...")
            try:
                passing = fbref.read_team_match_stats(stat_type="passing")
                if not passing.empty:
                    passing = prepare_for_csv(passing)

                    if os.path.exists(team_pass_path):
                        existing_pass = pd.read_csv(team_pass_path, low_memory=False)
                        season_str = season
                        if 'season' in existing_pass.columns:
                            existing_pass = existing_pass[existing_pass['season'].astype(str) != season_str]
                        passing = pd.concat([existing_pass, passing], ignore_index=True)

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
                        player_stats = prepare_for_csv(player_stats)

                        if os.path.exists(player_stats_path):
                            existing_players = pd.read_csv(player_stats_path, low_memory=False)
                            season_str = season
                            if 'season' in existing_players.columns:
                                existing_players = existing_players[existing_players['season'].astype(str) != season_str]
                            player_stats = pd.concat([existing_players, player_stats], ignore_index=True)

                        player_stats.to_csv(player_stats_path, index=False)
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
