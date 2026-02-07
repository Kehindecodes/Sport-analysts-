import os
import sys

# Add src to sys.path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from app.api import get_predictor, get_match_outcome_predictor

def debug_prediction():
    predictor = get_predictor()
    match_outcome_predictor = get_match_outcome_predictor()

    home_team = "Arsenal"
    away_team = "Sunderland"
    date = "2026-02-07"
    league_name = "Premier League"

    print(f"Debugging {home_team} vs {away_team} on {date}")

    btts_pred = predictor.predict_btts(home_team, away_team, date, league_name)
    print(f"BTTS: {btts_pred}")

    goals_pred = predictor.predict_goals(home_team, away_team, date, league_name)
    print(f"Goals: {goals_pred}")

    corners_home = predictor.predict_corners(home_team, away_team, 1, date, league_name)
    print(f"Corners Home: {corners_home}")

    match_outcome_pred = match_outcome_predictor.predict_match(home_team, away_team, date)
    print(f"Match Outcome: {match_outcome_pred}")

if __name__ == "__main__":
    debug_prediction()
