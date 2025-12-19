
import sys
import os
import pandas as pd
import joblib

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from app.inference import MatchOutcomePredictor

def debug_prediction():
    print("Initializing MatchOutcomePredictor...")
    try:
        predictor = MatchOutcomePredictor()
    except Exception as e:
        print(f"FAILED to initialize: {e}")
        return

    # Case 1: Bayern vs Mainz (Should be Home Win)
    print("\n--- CASE 1: Bayern Munich vs Mainz 05 (Future) ---")
    home = "Bayern Munich"
    away = "Mainz 05"
    date = "2025-12-15"

    h_elo = predictor.elo_ratings.get(home, 1500)
    a_elo = predictor.elo_ratings.get(away, 1500)
    print(f"Elo: {home}={h_elo:.0f}, {away}={a_elo:.0f} (Diff: {h_elo-a_elo:.0f})")

    pred = predictor.predict_match(home, away, date)
    print(f"Prediction: Home {pred['home_win']*100:.1f}%, Draw {pred['draw']*100:.1f}%, Away {pred['away_win']*100:.1f}%")

    # Case 2: Man Utd vs Bournemouth (Should favor Bournemouth or be close)
    print("\n--- CASE 2: Manchester Utd vs Bournemouth (Current) ---")
    home = "Manchester Utd"
    away = "Bournemouth"

    h_elo = predictor.elo_ratings.get(home, 1500)
    a_elo = predictor.elo_ratings.get(away, 1500)
    print(f"Elo: {home}={h_elo:.0f}, {away}={a_elo:.0f} (Diff: {h_elo-a_elo:.0f})")

    pred = predictor.predict_match(home, away, date)
    print(f"Prediction: Home {pred['home_win']*100:.1f}%, Draw {pred['draw']*100:.1f}%, Away {pred['away_win']*100:.1f}%")

if __name__ == "__main__":
    debug_prediction()
