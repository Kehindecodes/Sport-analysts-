import os
import sys
import json
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

# Mock env
os.environ['API_FOOTBALL_KEY'] = 'bd2e2108c681760a6a533e566033c982'

from app.api import app
from fastapi.testclient import TestClient

client = TestClient(app)

def test_get_matches():
    today = datetime.now().strftime('%Y-%m-%d')
    print(f"Fetching matches for {today}...")
    response = client.get(f"/api/matches?date={today}")

    if response.status_code != 200:
        print(f"Error: {response.status_code}")
        print(response.text)
        return

    data = response.json()
    matches = data.get('matches', [])
    print(f"Found {len(matches)} matches.")

    for match in matches:
        print(f"[{match['league']}] {match['home_team']} {match.get('score', 'v')} {match['away_team']} - Status: {match['status']}")
        if match['predictions']:
            print(f"  Outcome: Home {match['predictions']['match_outcome']['home_win']:.2f}, Draw {match['predictions']['match_outcome']['draw']:.2f}, Away {match['predictions']['match_outcome']['away_win']:.2f}")

if __name__ == "__main__":
    test_get_matches()
