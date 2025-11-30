import requests
import json
import pandas as pd

def test_batch_btts():
    url = "http://127.0.0.1:8000/predict_btts"

    fixtures = [
        ("Arsenal", "Chelsea"),
        ("Liverpool", "Manchester City"),
        ("Aston Villa", "Tottenham"),
        ("Newcastle Utd", "Manchester Utd"),
        ("West Ham", "Brighton"),
        ("Wolves", "Everton"),
        ("Crystal Palace", "Fulham"),
        ("Brentford", "Bournemouth"),
        ("Sheffield Utd", "Burnley"),
        ("Luton Town", "Nott'ham Forest")
    ]

    results = []

    for home, away in fixtures:
        data = {
            "player": "Match",
            "team": home,
            "opponent": away,
            "date": "2025-12-01",
            "is_home": 1
        }

        try:
            response = requests.post(url, json=data)
            if response.status_code == 200:
                res = response.json()
                results.append({
                    "Home": home,
                    "Away": away,
                    "Prob": res.get("btts_prob"),
                    "Prediction": res.get("btts_yes")
                })
            else:
                print(f"Error for {home} vs {away}: {response.text}")
        except Exception as e:
            print(f"Request failed for {home} vs {away}: {e}")

    df = pd.DataFrame(results)
    print(df)
    print("\nSummary:")
    print(df['Prediction'].value_counts())

if __name__ == "__main__":
    test_batch_btts()
