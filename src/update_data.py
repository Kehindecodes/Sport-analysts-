import os
import pandas as pd
from datetime import date
import soccerdata
from fetch_all_data_robust import fetch_data_for_league
from merge_data import merge_data

def update_daily_data():
    print("Starting daily data update...")
    today = date.today()

    leagues = ["ENG-Premier League", "ESP-La Liga", "ITA-Serie A", "GER-Bundesliga", "FRA-Ligue 1"]
    active_leagues = []

    # 1. Check Schedule
    print("Checking schedules...")
    for league in leagues:
        try:
            # Quick schedule check
            fbref = soccerdata.FBref(leagues=[league], seasons=["2526"])
            schedule = fbref.read_schedule()

            if not schedule.empty:
                if 'date' in schedule.columns:
                    # Robust date parsing
                    schedule['date'] = pd.to_datetime(schedule['date'], errors='coerce').dt.date
                    schedule = schedule.dropna(subset=['date'])

                    matches_today = schedule[schedule['date'] == today]

                    if not matches_today.empty:
                        print(f"Matches found for {league} today.")
                        active_leagues.append(league)

                        # Save schedule
                        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                        league_safe_name = league.replace(" ", "_").replace("-", "_")
                        raw_data_dir = os.path.join(base_dir, "data", "raw", league_safe_name)
                        os.makedirs(raw_data_dir, exist_ok=True)
                        schedule_path = os.path.join(raw_data_dir, "schedule.csv")
                        schedule.to_csv(schedule_path, index=False)
        except Exception as e:
            print(f"Error checking schedule for {league}: {e}")

    if not active_leagues:
        print("No matches scheduled for today.")
        return

    # 2. Fetch Stats
    print(f"Fetching data for {len(active_leagues)} active leagues: {active_leagues}")
    for league in active_leagues:
        try:
            # Only fetch the current season (2526) to save time
            fetch_data_for_league(league, seasons=["2526"])
        except Exception as e:
            print(f"Error fetching data for {league}: {e}")

    # 3. Merge Data
    print("Merging data...")
    try:
        merge_data()
    except Exception as e:
        print(f"Error merging data: {e}")

    print("Data update complete.")

if __name__ == "__main__":
    update_daily_data()
