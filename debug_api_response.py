import sys
import os
import pandas as pd
from datetime import date

# Add src to path
sys.path.append(os.path.join(os.getcwd(), "src"))

from inference import ShotPredictor

def test_predictions():
    predictor = ShotPredictor()

    # Pick a match from schedule
    schedule_path = "data/raw/ESP_La_Liga/schedule.csv"
    if not os.path.exists(schedule_path):
        print("Schedule not found")
        return

    df = pd.read_csv(schedule_path)
    # Get a match from today or recent
    # For debugging, just pick the first row
    row = df.iloc[0]
    home_team = row['home_team']
    away_team = row['away_team']
    match_date = row['date']
    league = "La Liga"

    print(f"Testing prediction for {home_team} vs {away_team} on {match_date}")

    goals_pred = predictor.predict_goals(home_team, away_team, match_date, league)
    corners_home = predictor.predict_corners(home_team, away_team, 1, match_date, league)
    corners_away = predictor.predict_corners(away_team, home_team, 0, match_date, league)

    print("\n--- Goals Prediction ---")
    print(goals_pred)

    print("\n--- Corners Prediction (Home) ---")
    print(corners_home)

    print("\n--- Corners Prediction (Away) ---")
    print(corners_away)

    total_corners = corners_home['predicted_corners'] + corners_away['predicted_corners']
    print(f"\nTotal Corners: {total_corners}")

    # Check if values are identical
    if goals_pred['prob_over_2_5'] == corners_home['prob_over_5_5']: # Just comparing random probs
        print("WARNING: Goals prob_over_2_5 equals Corners prob_over_5_5 (could be coincidence)")

if __name__ == "__main__":
    test_predictions()
