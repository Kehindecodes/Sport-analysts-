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
                wait = 10
                logging.warning(f"Non-429 error. Waiting {wait}s...")
                time.sleep(wait)

    logging.error("Max retries exceeded.")
    return pd.DataFrame() # Return empty DF on failure

def fetch_passing_types():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "data", "raw", "missing_data")
    os.makedirs(output_dir, exist_ok=True)

    leagues = ["ESP-La Liga", "GER-Bundesliga", "FRA-Ligue 1", "ITA-Serie A"]
    season = "2526"

    logging.info(f"Fetching passing_types for {leagues} - Season {season}")

    fbref = soccerdata.FBref(leagues=leagues, seasons=[season], no_cache=True)

    # Team Passing Types (contains Corners 'CK' and Crosses 'Crs')
    if not os.path.exists(os.path.join(output_dir, "team_passing_types_stats_2526.csv")):
        logging.info("Fetching team passing_types...")
        passing_types = robust_call(fbref.read_team_match_stats, stat_type="passing_types")
        if not passing_types.empty:
            passing_types.to_csv(os.path.join(output_dir, "team_passing_types_stats_2526.csv"))
            logging.info("Saved passing_types stats.")
    else:
        logging.info("Passing types stats already exists. Skipping.")

    logging.info("Done.")

if __name__ == "__main__":
    fetch_passing_types()
