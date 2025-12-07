import requests
import json

API_KEY = "f5a68831242bdbd0ff8455c73ca7cf06"
SPORT = "basketball_nba"
REGIONS = "us"
MARKETS = "h2h,spreads"
ODDS_FORMAT = "decimal"
DATE_FORMAT = "iso"

def fetch_odds():
    print(f"Fetching NBA odds from The Odds API...")
    url = f"https://api.the-odds-api.com/v4/sports/{SPORT}/odds"
    params = {
        "api_key": API_KEY,
        "regions": REGIONS,
        "markets": MARKETS,
        "oddsFormat": ODDS_FORMAT,
        "dateFormat": DATE_FORMAT,
    }

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()

        print(f"Successfully fetched {len(data)} games.")

        if data:
            # Print first game structure
            print("\nSample Game Data:")
            print(json.dumps(data[0], indent=2))

            # Check specifically for spreads
            game = data[0]
            for bookmaker in game.get('bookmakers', []):
                print(f"\nBookmaker: {bookmaker['key']}")
                for market in bookmaker.get('markets', []):
                    if market['key'] == 'spreads':
                        print("  Spreads:")
                        for outcome in market['outcomes']:
                            print(f"    {outcome['name']}: {outcome['point']} (Price: {outcome['price']})")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    fetch_odds()
