import soccerdata
import logging
import os

logging.basicConfig(level=logging.INFO)

def test_fetch():
    league = "ESP-La Liga"
    season = "2526"
    print(f"Testing fetch for {league} {season}...")

    try:
        fbref = soccerdata.FBref(leagues=[league], seasons=[season])
        print("FBref initialized.")

        print("Fetching player summary stats...")
        player_stats = fbref.read_player_match_stats(stat_type="summary")

        if not player_stats.empty:
            print(f"Success! Fetched {len(player_stats)} rows.")
            print(player_stats.head())
        else:
            print("Fetched empty dataframe.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_fetch()
