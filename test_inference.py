
import sys
import os
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from app.inference import MatchOutcomePredictor

def test_prediction():
    print("Initializing MatchOutcomePredictor...")
    try:
        predictor = MatchOutcomePredictor()
    except Exception as e:
        print(f"FAILED to initialize: {e}")
        return

    print("\nPredicting match: Arsenal vs Liverpool...")
    # Using a recent date to ensure we have some history
    pred = predictor.predict_match("Arsenal", "Liverpool", date_str="2025-05-01")

    print("\nPrediction Result:")
    print(pred)

    # Validation
    if "error" in pred:
        print("\nFAILED: Prediction returned error.")
    else:
        total_prob = pred['home_win'] + pred['draw'] + pred['away_win']
        print(f"\nTotal Probability: {total_prob:.4f}")
        if 0.99 <= total_prob <= 1.01:
            print("SUCCESS: Probabilities sum to approx 1.0")
        else:
            print("WARNING: Probabilities do not sum to 1.0")

if __name__ == "__main__":
    test_prediction()
