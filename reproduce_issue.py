
import sys
import os
from fastapi import HTTPException

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

# Import the endpoint function from api.py
from api import get_player_team, predict_passes, PredictionRequest

def test_api_endpoint(name):
    print(f"Testing API endpoint with name: '{name}'")
    try:
        # The endpoint returns a dict {"team": team_name}
        result = get_player_team(name)
        print(f"Result for '{name}': {result}")
    except HTTPException as e:
        print(f"HTTPException for '{name}': {e.detail}")
    except Exception as e:
        print(f"Error for '{name}': {e}")

def test_passes_prediction(name):
    print(f"Testing Passes Prediction for: '{name}'")
    try:
        # Construct a dummy request
        # We need a valid team and opponent for the prediction to work,
        # but since we are just testing if the player is found, we can use placeholders
        # if the model handles them, or try to use real ones if known.
        # Based on previous test, Zubimendi is in Arsenal.
        req = PredictionRequest(
            player=name,
            team="Arsenal",
            opponent="Liverpool", # Dummy opponent
            date="2025-10-01", # Dummy date
            is_home=True,
            league="ENG_Premier_League"
        )
        result = predict_passes(req)
        print(f"Pass Prediction Result for '{name}': {result}")
    except HTTPException as e:
        print(f"HTTPException for '{name}': {e.detail}")
    except Exception as e:
        print(f"Error for '{name}': {e}")

if __name__ == "__main__":
    # Test with the previously missing player
    test_api_endpoint("Martín Zubimendi")
    test_passes_prediction("Martín Zubimendi")

    # Test with URL encoded version
    test_api_endpoint("Mart%C3%ADn+Zubimendi")
    test_passes_prediction("Mart%C3%ADn+Zubimendi")

    # Test with another player
    test_api_endpoint("Aarón Martín")
