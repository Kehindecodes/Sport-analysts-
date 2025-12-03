from inference import MatchOutcomePredictor
import pandas as pd

def verify_model():
    print("Initializing MatchOutcomePredictor...")
    predictor = MatchOutcomePredictor()

    # Test Case: Arsenal vs Liverpool (Recent match)
    # Note: We need teams that exist in our training data.
    home_team = "Arsenal"
    away_team = "Liverpool"
    date = "2025-12-01" # Future date relative to some data, or recent past

    print(f"Predicting for {home_team} vs {away_team} on {date}...")
    prediction = predictor.predict_match(home_team, away_team, date)

    print("Prediction Result:")
    print(prediction)

    # Check if probabilities sum to ~1
    total_prob = prediction['home_win'] + prediction['draw'] + prediction['away_win']
    print(f"Total Probability: {total_prob:.4f}")

    if 0.99 <= total_prob <= 1.01:
        print("Verification Passed: Probabilities are valid.")
    else:
        print("Verification Failed: Probabilities do not sum to 1.")

if __name__ == "__main__":
    verify_model()
