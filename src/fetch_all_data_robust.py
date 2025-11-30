import soccerdata
import pandas as pd
import os
import time
import logging
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_data_for_league(league):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Create league-specific directory to avoid write conflicts
    league_safe_name = league.replace(" ", "_").replace("-", "_")
    raw_data_dir = os.path.join(base_dir, "data", "raw", league_safe_name)
    os.makedirs(raw_data_dir, exist_ok=True)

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
            logging.info("Fetching schedule...")
            schedule = fbref.read_schedule()
            if not schedule.empty:
                if os.path.exists(schedule_path):
                    schedule.to_csv(schedule_path, mode='a', header=False, index=False)
                else:
                    schedule.to_csv(schedule_path, index=False)
                logging.info(f"Saved {len(schedule)} schedule rows.")

            # 2. Team Stats
            logging.info("Fetching team possession...")
            try:
                poss = fbref.read_team_match_stats(stat_type="possession")
                if not poss.empty:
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
