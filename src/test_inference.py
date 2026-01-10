#!/usr/bin/env python3
"""Test inference with updated models."""

import sys
sys.path.insert(0, '.')

from app.inference import ShotPredictor

predictor = ShotPredictor()

# Test BTTS
print("=== Testing BTTS ===")
try:
    btts_result = predictor.predict_btts("Arsenal", "Chelsea", "2025-12-20", "ENG_Premier_League")
    print(f"BTTS Result: {btts_result}")
except Exception as e:
    print(f"BTTS Error: {e}")

# Test Goals
print("\n=== Testing Goals ===")
try:
    goals_result = predictor.predict_goals("Arsenal", "Chelsea", "2025-12-20", "ENG_Premier_League")
    print(f"Goals Result: {goals_result}")
except Exception as e:
    print(f"Goals Error: {e}")

# Test Asian Handicap
print("\n=== Testing Asian Handicap ===")
try:
    ah_result = predictor.predict_asian_handicap("Arsenal", "Chelsea", "2025-12-20", -0.5, "ENG_Premier_League")
    print(f"Asian Handicap Result: {ah_result}")
except Exception as e:
    print(f"Asian Handicap Error: {e}")

print("\n Done testing!")
