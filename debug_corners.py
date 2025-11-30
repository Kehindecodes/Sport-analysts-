import sys
import os
import pandas as pd
sys.path.append('src')
from inference import ShotPredictor

print("Initializing ShotPredictor...")
predictor = ShotPredictor()

print("\n--- Debugging predict_corners ---")
# Use a known team and opponent from the data
team = "Arsenal"
opponent = "Liverpool"
date = "2025-10-01" # Future date, should use latest stats
league = "ENG_Premier_League"

print(f"Predicting corners for {team} vs {opponent} on {date}...")
try:
    result = predictor.predict_corners(team=team, opponent=opponent, date=date, is_home=1, league=league)
    print("Prediction successful!")
    print(result)
except Exception as e:
    print(f"Prediction failed: {e}")
    import traceback
    traceback.print_exc()
