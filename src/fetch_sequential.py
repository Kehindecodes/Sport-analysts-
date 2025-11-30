import time
import logging
from fetch_all_data_robust import fetch_data_for_league
from fetch_corners_data import fetch_corners_data_for_league

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_sequential_fetch():
    leagues = [
        "ESP-La Liga",
        "GER-Bundesliga",
        "FRA-Ligue 1"
    ]

    for league in leagues:
        logging.info(f"=== Starting Sequential Fetch for {league} ===")
        try:
            logging.info(f"Fetching robust data (Schedule, Team Stats, Player Stats) for {league}...")
            fetch_data_for_league(league)

            logging.info(f"Fetching corners data (Shooting, Passing Types) for {league}...")
            fetch_corners_data_for_league(league)

            logging.info(f"=== Finished {league}. Sleeping for 60 seconds to cool down... ===")
            time.sleep(60) # Generous cool down to avoid 429
        except Exception as e:
            logging.error(f"Error processing {league}: {e}")

    logging.info("All sequential fetches complete.")

if __name__ == "__main__":
    run_sequential_fetch()
