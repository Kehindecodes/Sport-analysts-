import requests
import json
import sys

def test_corners_prediction():
    url = "http://localhost:8000/predict_corners"
    data = {
        "player": "Match", # Not used for corners but required by schema
        "team": "Arsenal",
        "opponent": "Liverpool",
        "date": "2025-12-01",
        "is_home": 1,
        "league": "ENG-Premier League"
    }

    # We can't easily test the running server without starting it.
    # Instead, let's import the predictor and test directly.
    try:
        from src.inference import ShotPredictor
        predictor = ShotPredictor()
        prediction = predictor.predict_corners(
            team="Arsenal",
            opponent="Liverpool",
            is_home=1,
            date="2025-12-01",
            league="ENG-Premier League"
        )
        print(f"Prediction for Arsenal vs Liverpool (Home): {prediction}")
        assert isinstance(prediction, dict)
        assert 'predicted_corners' in prediction
        assert 'prob_over_5_5' in prediction
        assert 'prob_over_8_5' in prediction
        assert prediction['predicted_corners'] >= 0
        print("Verification Successful!")
    except Exception as e:
        print(f"Verification Failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    test_corners_prediction()
