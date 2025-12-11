import soccerdata
import pandas as pd
import os

def fetch_team_stats():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_dir = os.path.join(base_dir, "data", "raw")
    os.makedirs(raw_data_dir, exist_ok=True)

    seasons = ["2526"]
    leagues = ["ENG-Premier League", "ESP-La Liga", "ITA-Serie A", "GER-Bundesliga", "FRA-Ligue 1"]

    print("Fetching team match stats for 5 leagues, 5 seasons...")

    try:
        team_stats_list = []
        team_passing_list = []

        for season in seasons:
            print(f"Fetching team stats for season {season}...")
            fbref_season = soccerdata.FBref(leagues=leagues, seasons=season)

            # Possession
            try:
                ts = fbref_season.read_team_match_stats(stat_type="possession")
                team_stats_list.append(ts)
            except Exception as e:
                print(f"Error fetching possession for {season}: {e}")

            # Passing
            try:
                tp = fbref_season.read_team_match_stats(stat_type="passing")
                team_passing_list.append(tp)
            except Exception as e:
                print(f"Error fetching passing for {season}: {e}")

        # Load existing data if available
        existing_poss_path = os.path.join(raw_data_dir, "team_possession_stats.csv")
        existing_pass_path = os.path.join(raw_data_dir, "team_passing_stats.csv")

        existing_poss = pd.DataFrame()
        existing_pass = pd.DataFrame()

        if os.path.exists(existing_poss_path):
            print("Loading existing possession stats...")
            existing_poss = pd.read_csv(existing_poss_path)

        if os.path.exists(existing_pass_path):
            print("Loading existing passing stats...")
            existing_pass = pd.read_csv(existing_pass_path)

        if team_stats_list:
            new_poss = pd.concat(team_stats_list)
            # Concat with existing
            combined_poss = pd.concat([existing_poss, new_poss])
            # Drop duplicates (based on team, date, opponent?)
            # Or just write all and let preprocessing handle it?
            # Better to drop duplicates to keep file clean.
            # Assuming 'game_id' or similar unique key?
            # Let's drop duplicates by all columns.
            combined_poss = combined_poss.drop_duplicates()
            combined_poss.to_csv(existing_poss_path, index=False)
            print(f"Team possession stats saved. Total rows: {len(combined_poss)}")

        if team_passing_list:
            new_pass = pd.concat(team_passing_list)
            combined_pass = pd.concat([existing_pass, new_pass])
            combined_pass = combined_pass.drop_duplicates()
            combined_pass.to_csv(existing_pass_path, index=False)
            print(f"Team passing stats saved. Total rows: {len(combined_pass)}")

    except Exception as e:
        print(f"Error fetching team stats: {e}")

if __name__ == "__main__":
    fetch_team_stats()
