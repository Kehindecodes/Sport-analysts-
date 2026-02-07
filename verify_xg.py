import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.app.inference import ShotPredictor

def verify():
    predictor = ShotPredictor()

    test_cases = [
        {
            "desc": "HIGH SCORING / CHAOS TEST (Man City vs Newcastle)",
            "home": "Manchester City",
            "away": "Newcastle Utd",
            "date": "2022-05-08",
            "league": "English_Premier_League"
        },
        {
            "desc": "CLEAN SHEET / DEFENSIVE DOMINANCE (Liverpool vs Watford)",
            "home": "Liverpool",
            "away": "Watford",
            "date": "2022-04-02",
            "league": "English_Premier_League"
        },
        {
            "desc": "EXTREME HIGH SCORING (Man City vs Leeds)",
            "home": "Manchester City",
            "away": "Leeds United",
            "date": "2021-12-14",
            "league": "English_Premier_League"
        },
        {
            "desc": "EXTREME LOW SCORING (Burnley vs Norwich)",
            "home": "Burnley",
            "away": "Norwich City",
            "date": "2022-04-10",
            "league": "English_Premier_League"
        },
        {
            "desc": "LOW SCORING / DYNAMIC RHO TEST (Wolves vs Burnley)",
            "home": "Wolves",
            "away": "Burnley",
            "date": "2021-12-01",
            "league": "English_Premier_League"
        }
    ]

    for case in test_cases:
        print(f"\n=== {case['desc']} ===")
        res = predictor.predict_goals(case['home'], case['away'], case['date'], league=case['league'])

        if res:
            print(f"Match: {case['home']} vs {case['away']}")
            print(f"Source: {res.get('xg_source')}")
            print(f"Home xG: {res.get('home_xg'):.2f}")
            print(f"Away xG: {res.get('away_xg'):.2f}")
            print(f"Predicted Total: {res.get('predicted_goals'):.2f}")
            print(f"Dynamic Rho: {res.get('dynamic_rho', 'N/A')}")
            print(f"Home CS Rate (L5): {res.get('home_cs_rate_L5', 0):.0%}")
            print(f"Away CS Rate (L5): {res.get('away_cs_rate_L5', 0):.0%}")
            print(f"H2H Total Avg: {res.get('h2h_total_avg', 0):.2f}")

            # Highlight Enhancements
            if res.get('h2h_total_avg', 0) > 3.5:
                print("⚡ Chaos Multiplier ACTIVE")
            if res.get('home_cs_rate_L5', 0) > 0.5:
                print("🛡️ Home Defense Bonus ACTIVE (Reduced Away xG)")
            if res.get('away_cs_rate_L5', 0) > 0.4:
                print("🛡️ Away Defense Bonus ACTIVE (Reduced Home xG)")

            rho = res.get('dynamic_rho', 0)
            if rho == -0.02:
                print("📈 High Scoring Rho (-0.02)")
            elif rho == -0.10:
                print("📉 Low Scoring Rho (-0.10)")
        else:
            print("Prediction failed")

if __name__ == "__main__":
    verify()
