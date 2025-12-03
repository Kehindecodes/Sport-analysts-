import sys
import os
import pandas as pd
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.inference import MatchOutcomePredictor

def debug_prediction():
    predictor = MatchOutcomePredictor()

    home_team = "Burnley"
    away_team = "Crystal Palace"
    date = "2025-12-03"

    print(f"Predicting for {home_team} vs {away_team} on {date}")

    # Get stats directly to inspect them
    home_stats = predictor.get_recent_stats(home_team, pd.to_datetime(date), is_home=True)
    away_stats = predictor.get_recent_stats(away_team, pd.to_datetime(date), is_home=False)
    h2h_stats = predictor.get_h2h_stats(home_team, away_team)

    print("\n--- Input Features ---")
    print(f"Home Stats ({home_team}):")
    print(home_stats)

    print(f"\nAway Stats ({away_team}):")
    print(away_stats)

    print(f"\nH2H Stats:")
    print(h2h_stats)

    # Run prediction
    pred = predictor.predict_match(home_team, away_team, date)
    print("\n--- Prediction ---")
    print(pred)

if __name__ == "__main__":
    debug_prediction()
