import sys
import os
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from inference import ShotPredictor

def verify_all():
    predictor = ShotPredictor()

    test_cases = [
        {"league": "ITA-Serie A", "team": "Sassuolo", "opponent": "Como", "date": "2025-11-28", "is_home": 1},
        {"league": "ENG-Premier League", "team": "Everton", "opponent": "Manchester Utd", "date": "2025-11-24", "is_home": 1},
        {"league": "ESP-La Liga", "team": "Athletic Club", "opponent": "Levante", "date": "2025-11-29", "is_home": 1},
        {"league": "GER-Bundesliga", "team": "Köln", "opponent": "Werder Bremen", "date": "2025-11-29", "is_home": 1},
        {"league": "FRA-Ligue 1", "team": "Toulouse", "opponent": "Marseille", "date": "2025-11-29", "is_home": 0} # Toulouse was Away in tail output? "Marseille-Toulouse"
    ]

    print("\n--- Verifying Corners Predictions ---\n")

    for case in test_cases:
        print(f"Testing {case['league']}: {case['team']} vs {case['opponent']} ({case['date']})")
        try:
            pred = predictor.predict_corners(
                team=case['team'],
                opponent=case['opponent'],
                is_home=case['is_home'],
                date=case['date'],
                league=case['league']
            )

            if pred:
                print(f"Prediction: {pred['predicted_corners']:.2f} corners")
                print(f"Prob > 5.5: {pred['prob_over_5_5']:.1%}")
                print(f"Range: {pred['lower_bound']} - {pred['upper_bound']}")

                if pred['predicted_corners'] == 0.0:
                    print("❌ FAILED: Prediction is 0.0")
                else:
                    print("✅ PASSED")
            else:
                print("❌ FAILED: No prediction returned")
        except Exception as e:
            print(f"❌ ERROR: {e}")
        print("-" * 30)

if __name__ == "__main__":
    verify_all()
