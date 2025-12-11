import soccerdata
import pandas as pd
import os
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def robust_call(func, *args, **kwargs):
    max_retries = 5
    base_delay = 30 # Start with 30s for 429

    for i in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            error_msg = str(e).lower()
            if "429" in error_msg or "too many requests" in error_msg:
                wait = base_delay * (2 ** i)
                logging.warning(f"Rate limit hit (429). Waiting {wait}s before retry {i+1}/{max_retries}...")
                time.sleep(wait)
            else:
                logging.error(f"Error: {e}")
                # For other errors, maybe we wait a bit and retry too?
                # Connection errors etc.
                wait = 10
                logging.warning(f"Non-429 error. Waiting {wait}s...")
                time.sleep(wait)

    logging.error("Max retries exceeded.")
    return pd.DataFrame() # Return empty DF on failure

def fetch_missing_leagues():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "data", "raw", "missing_data")
    os.makedirs(output_dir, exist_ok=True)

    leagues = ["ESP-La Liga", "GER-Bundesliga", "FRA-Ligue 1", "ITA-Serie A"]
    season = "2526"

    logging.info(f"Fetching data for {leagues} - Season {season}")

    fbref = soccerdata.FBref(leagues=leagues, seasons=[season], no_cache=True)

    # 1. Schedule
    if not os.path.exists(os.path.join(output_dir, "schedule_2526.csv")):
        logging.info("Fetching schedule...")
        schedule = robust_call(fbref.read_schedule)
        if not schedule.empty:
            schedule.to_csv(os.path.join(output_dir, "schedule_2526.csv"))
            logging.info("Saved schedule.")
    else:
        logging.info("Schedule already exists. Skipping.")

    # 2. Player Stats
    if not os.path.exists(os.path.join(output_dir, "player_summary_stats_2526.csv")):
        logging.info("Fetching player summary stats...")
        player_stats = robust_call(fbref.read_player_match_stats, stat_type="summary")
        if not player_stats.empty:
            player_stats.to_csv(os.path.join(output_dir, "player_summary_stats_2526.csv"))
            logging.info("Saved player stats.")
    else:
        logging.info("Player stats already exists. Skipping.")

    # 3. Team Stats
    if not os.path.exists(os.path.join(output_dir, "team_possession_stats_2526.csv")):
        logging.info("Fetching team possession...")
        poss = robust_call(fbref.read_team_match_stats, stat_type="possession")
        if not poss.empty:
            poss.to_csv(os.path.join(output_dir, "team_possession_stats_2526.csv"))
            logging.info("Saved possession stats.")
    else:
        logging.info("Possession stats already exists. Skipping.")

    if not os.path.exists(os.path.join(output_dir, "team_passing_stats_2526.csv")):
        logging.info("Fetching team passing...")
        passing = robust_call(fbref.read_team_match_stats, stat_type="passing")
        if not passing.empty:
            passing.to_csv(os.path.join(output_dir, "team_passing_stats_2526.csv"))
            logging.info("Saved passing stats.")
    else:
        logging.info("Passing stats already exists. Skipping.")

    if not os.path.exists(os.path.join(output_dir, "team_shooting_stats_2526.csv")):
        logging.info("Fetching team shooting...")
        shooting = robust_call(fbref.read_team_match_stats, stat_type="shooting")
        if not shooting.empty:
            shooting.to_csv(os.path.join(output_dir, "team_shooting_stats_2526.csv"))
            logging.info("Saved shooting stats.")
    else:
        logging.info("Shooting stats already exists. Skipping.")

    logging.info("Done.")

if __name__ == "__main__":
    fetch_missing_leagues()
