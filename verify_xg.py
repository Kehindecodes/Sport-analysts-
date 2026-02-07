import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.app.inference import ShotPredictor

def verify():
    predictor = ShotPredictor()
    # Test Arsenal vs Sunderland (EPL)
    res = predictor.predict_goals("Arsenal", "Sunderland", "2026-02-07", league="English_Premier_League")

    print("=== ARSENAL VS SUNDERLAND ===")
    if res:
        print(f"Source: {res.get('xg_source')}")
        print(f"Home xG: {res.get('home_xg'):.2f}")
        print(f"Away xG: {res.get('away_xg'):.2f}")
        print(f"Predicted Total: {res.get('predicted_goals'):.2f}")
    else:
        print("Prediction failed")

    # Test a match where Understat might not have data (e.g. unknown league)
    res2 = predictor.predict_goals("Team A", "Team B", "2026-02-07", league="Unknown")
    print("\n=== UNKNOWN LEAGUE FALLBACK ===")
    if res2:
        print(f"Source: {res2.get('xg_source')}")
        print(f"Home xG: {res2.get('home_xg'):.2f}")
        print(f"Away xG: {res2.get('away_xg'):.2f}")
    else:
        print("Prediction failed (expected if no fallback stats found)")

if __name__ == "__main__":
    verify()
