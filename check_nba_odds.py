import inspect
from nba_api.stats import endpoints

def find_odds_endpoints():
    print("Searching for odds/betting endpoints in nba_api...")
    all_classes = inspect.getmembers(endpoints, inspect.isclass)

    odds_candidates = []
    for name, cls in all_classes:
        if 'odd' in name.lower() or 'bet' in name.lower() or 'line' in name.lower():
            odds_candidates.append(name)

    print(f"Found {len(odds_candidates)} potential endpoints:")
    for c in odds_candidates:
        print(f"- {c}")

if __name__ == "__main__":
    find_odds_endpoints()
