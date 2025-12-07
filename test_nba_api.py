#!/usr/bin/env python3
"""Test script for NBA prediction endpoint"""

import requests
import json

API_URL = "http://localhost:8000/api"

def test_nba_prediction():
    """Test NBA point spread prediction"""
    payload = {
        "home_team": "Lakers",
        "away_team": "Warriors",
        "date": "2025-12-07",
        "home_pace": 100.5,
        "away_pace": 98.2,
        "home_off_rtg": 115.3,
        "away_off_rtg": 112.8,
        "home_def_rtg": 108.5,
        "away_def_rtg": 110.2,
        "home_tov": 12.5,
        "away_tov": 14.2,
        "home_reb": 45.3,
        "away_reb": 42.1,
        "home_rest": 2,
        "away_rest": 3
    }

    print("Testing NBA Prediction Endpoint...")
    print(f"Request: {json.dumps(payload, indent=2)}")

    try:
        response = requests.post(f"{API_URL}/nba/predict", json=payload)
        response.raise_for_status()

        result = response.json()
        print(f"\nResponse: {json.dumps(result, indent=2)}")
        print(f"\n✅ Predicted Margin: {result['predicted_margin']:.2f} points")
        print(f"   {result['home_team']} vs {result['away_team']}")

    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to API. Make sure the server is running.")
        print("   Run: python src/api.py")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_nba_prediction()
