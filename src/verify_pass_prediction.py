import requests
import json

def test_pass_prediction():
    url = "http://127.0.0.1:8000/predict_passes"
    data = {
        "player": "Declan Rice",
        "team": "Arsenal",
        "opponent": "Tottenham",
        "date": "2025-01-15",
        "is_home": 1
    }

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
    test_pass_prediction()
