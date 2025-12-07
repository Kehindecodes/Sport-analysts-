from nba_api.stats.endpoints import scoreboardv2
import pandas as pd
from datetime import datetime, timedelta

def check_time():
    # Fetch for tomorrow
    date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
    print(f"Checking schedule for {date}...")

    board = scoreboardv2.ScoreboardV2(game_date=date)
    games = board.game_header.get_data_frame()

    if not games.empty:
        print("Columns related to time:")
        print(games[['GAME_DATE_EST', 'GAME_STATUS_TEXT', 'WH_STATUS']].head())
    else:
        print("No games found.")

if __name__ == "__main__":
    check_time()
