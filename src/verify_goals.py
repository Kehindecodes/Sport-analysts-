import requests
import json

def test_goals_prediction():
    url = "http://127.0.0.1:8000/predict_goals"

    # Test Case 1: Man City vs Liverpool (High scoring potential)
    payload = {
        "player": "Match", # Ignored for goals
        "team": "Manchester City",
        "opponent": "Liverpool",
        "date": "2025-11-30",
        "is_home": True
    }

    print(f"Sending request for {payload['team']} vs {payload['opponent']}...")
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            data = response.json()
            print("\nPrediction Success!")
            print(json.dumps(data, indent=2))
        else:
            print(f"\nError: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"Request failed: {e}")

    # Test Case 2: Low scoring teams (e.g. Everton vs Sheffield Utd)
    payload2 = {
        "player": "Match",
        "team": "Everton",
        "opponent": "Sheffield United",
        "date": "2025-11-30",
        "is_home": True
    }

    print(f"\nSending request for {payload2['team']} vs {payload2['opponent']}...")
    try:
        response = requests.post(url, json=payload2)
        if response.status_code == 200:
            data = response.json()
            print("\nPrediction Success!")
            print(json.dumps(data, indent=2))
        else:
            print(f"\nError: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"Request failed: {e}")

if __name__ == "__main__":
    test_goals_prediction()
