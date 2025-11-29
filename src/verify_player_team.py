import requests
import json

def test_player_team_lookup():
    url = "http://127.0.0.1:8000/player_team"

    # Test cases
    players = ["Erling Haaland", "Bukayo Saka", "Mohamed Salah", "Non Existent Player"]

    for player in players:
        print(f"Looking up team for: {player}")
        try:
            response = requests.get(url, params={"player": player})
            print(f"Status Code: {response.status_code}")
            if response.status_code == 200:
                print("Response:", json.dumps(response.json(), indent=2))
            else:
                print("Error:", response.text)
        except Exception as e:
            print(f"Request failed: {e}")
        print("-" * 20)

if __name__ == "__main__":
    test_player_team_lookup()
