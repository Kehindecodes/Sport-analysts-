
import requests
import json

API_KEY = "f5a68831242bdbd0ff8455c73ca7cf06"

def check_football_odds():
    # Sport key for EPL is usually 'soccer_epl'
    SPORT = "soccer_epl"
    REGIONS = "uk" # UK odds are standard for football
    MARKETS = "h2h,spreads" # h2h = Match Winner, spreads = Handicap?
                             # We likely want 'h2h' (1X2) and maybe 'totals' (Over/Under)

    url = f"https://api.the-odds-api.com/v4/sports/{SPORT}/odds"
    params = {
        "api_key": API_KEY,
        "regions": REGIONS,
        "markets": "h2h,totals", # totals for Goals? btts might be distinct
        "oddsFormat": "decimal",
    }

    print(f"Fetching {SPORT} odds...")
    try:
        r = requests.get(url, params=params)
        r.raise_for_status()
        data = r.json()
        print(f"Found {len(data)} matches.")
        if data:
            print(json.dumps(data[0], indent=2))

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_football_odds()
