import requests
import json

def test_btts_prediction():
    url = "http://127.0.0.1:8000/predict_btts"

    data = {
        "player": "Match", # Ignored for BTTS
        "team": "Manchester City",
        "opponent": "Liverpool",
        "date": "2025-12-01",
        "is_home": 1
    }

    print(f"Sending request to {url}...")
    print(json.dumps(data, indent=2))

    try:
        response = requests.post(url, json=data)
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            print("Response:", json.dumps(response.json(), indent=2))
        else:
            print("Error:", response.text)
    except Exception as e:
        print(f"Request failed: {e}")

if __name__ == "__main__":
    test_btts_prediction()
