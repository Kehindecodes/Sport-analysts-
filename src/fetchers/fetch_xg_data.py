import asyncio
import json
import os
import time
from datetime import datetime
import aiohttp
from understat import Understat

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
XG_CACHE_FILE = os.path.join(CACHE_DIR, "understat_xg.json")
CACHE_EXPIRY = 86400  # 24 hours

# Mapping league names to Understat league keys
LEAGUE_MAPPING = {
    "English_Premier_League": "EPL",
    "Premier_League": "EPL",
    "EPL": "EPL",
    "ESP_La_Liga": "La_liga",
    "La_Liga": "La_liga",
    "GER_Bundesliga": "Bundesliga",
    "Bundesliga": "Bundesliga",
    "ITA_Serie_A": "Serie_A",
    "Serie_A": "Serie_A",
    "FRA_Ligue_1": "Ligue_1",
    "Ligue_1": "Ligue_1"
}

# Mapping team names from FBRef/Internal to Understat names
TEAM_MAPPING = {
    "Manchester Utd": "Manchester United",
    "Manchester City": "Manchester City",
    "Newcastle Utd": "Newcastle United",
    "Sheffield Utd": "Sheffield United",
    "Luton Town": "Luton",
    "Nott'm Forest": "Nottingham Forest",
    "Tottenham": "Tottenham",
    "West Ham": "West Ham",
    "Wolves": "Wolverhampton Wanderers",
    "Brighton": "Brighton",
    "Bournemouth": "Bournemouth",
    "Aston Villa": "Aston Villa",
    "Atlético Madrid": "Atletico Madrid",
    "Real Betis": "Real Betis",
    "Almería": "Almeria",
    "Cádiz": "Cadiz",
    "Monaco": "Monaco",
    "Lorient": "Lorient",
    "Clermont Foot": "Clermont Foot",
    "Paris S-G": "Paris Saint Germain",
    "Lyon": "Lyon",
    "Marseille": "Marseille",
    "Stades Reims": "Reims",
    "Le Havre": "Le Havre",
    "Milan": "AC Milan",
    "Internazionale": "Inter",
    "Hellas Verona": "Verona",
    "Bayern Munich": "Bayern Munich",
    "Dortmund": "Borussia Dortmund",
    "RB Leipzig": "RB Leipzig",
    "Leverkusen": "Bayer Leverkusen",
    "Gladbach": "Borussia M.Gladbach",
    "Eint Frankfurt": "Eintracht Frankfurt",
    "Mainz 05": "Mainz",
    "Köln": "FC Cologne",
    "Augsburg": "Augsburg",
    "Hoffenheim": "Hoffenheim",
    "Freiburg": "Freiburg",
    "Werder Bremen": "Werder Bremen",
    "Wolfsburg": "Wolfsburg",
    "Stuttgart": "VfB Stuttgart",
    "Darmstadt 98": "Darmstadt",
    "Heidenheim": "Heidenheim"
}

async def fetch_understat_xg(league_name):
    """Fetch season stats for all teams in a league from Understat."""
    us_league = LEAGUE_MAPPING.get(league_name)
    if not us_league:
        return None

    async with aiohttp.ClientSession() as session:
        understat = Understat(session)
        # Fetch current year stats (adjust if needed)
        current_year = datetime.now().year
        # If it's early in the year, we might still want the previous year's season ID
        # Understat uses start year as season ID (e.g. 2023 for 2023/24)
        if datetime.now().month < 8:
            season = str(current_year - 1)
        else:
            season = str(current_year)

        try:
            # get_teams returns a list of teams with their match history
            teams_data = await understat.get_teams(us_league, season)
            return teams_data
        except Exception as e:
            print(f"Error fetching Understat data for {league_name}: {e}")
            return None

def get_xg_data_source():
    """Get xG data from cache or fetch and rebuild."""
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)

    if os.path.exists(XG_CACHE_FILE):
        file_age = time.time() - os.path.getmtime(XG_CACHE_FILE)
        if file_age < CACHE_EXPIRY:
            with open(XG_CACHE_FILE, 'r') as f:
                return json.load(f)

    return None

async def update_xg_cache():
    """Fetch all leagues and update the cache."""
    print("Updating Understat xG cache...")
    all_data = {}

    leagues = ["EPL", "La_liga", "Bundesliga", "Serie_A", "Ligue_1"]

    for league_key in leagues:
        print(f"  Fetching {league_key}...")
        data = await fetch_understat_xg(league_key)
        if data:
            league_teams = {}
            for team_item in data:
                # team_item is a dict with 'title' and 'history'
                team_name = team_item['title']
                history = team_item.get('history', [])

                if not history:
                    continue

                total_xg = sum(float(m['xG']) for m in history)
                total_xga = sum(float(m['xGA']) for m in history)
                total_goals = sum(float(m['scored']) for m in history)
                total_missed = sum(float(m['missed']) for m in history)
                matches = len(history)

                league_teams[team_name] = {
                    "xg_avg": total_xg / matches if matches > 0 else 0,
                    "xga_avg": total_xga / matches if matches > 0 else 0,
                    "goals_avg": total_goals / matches if matches > 0 else 0,
                    "missed_avg": total_missed / matches if matches > 0 else 0,
                    "total_xg": total_xg,
                    "total_xga": total_xga,
                    "matches": matches
                }
            all_data[league_key] = league_teams

    if all_data:
        if not os.path.exists(CACHE_DIR):
            os.makedirs(CACHE_DIR)
        with open(XG_CACHE_FILE, 'w') as f:
            json.dump(all_data, f, indent=4)
        print("Understat xG cache updated successfully.")
        return all_data

    return None

def get_team_xg_stats(league_name, team_name, cache_data=None):
    """Helper to get standardized xG stats for a team."""
    if not cache_data:
        cache_data = get_xg_data_source()

    if not cache_data:
        return None

    us_league = LEAGUE_MAPPING.get(league_name)
    if not us_league or us_league not in cache_data:
        return None

    league_cache = cache_data[us_league]

    # Try direct match
    if team_name in league_cache:
        return league_cache[team_name]

    # Try mapping
    us_team_name = TEAM_MAPPING.get(team_name)
    if us_team_name and us_team_name in league_cache:
        return league_cache[us_team_name]

    # Fuzzy match
    import difflib
    matches = difflib.get_close_matches(team_name, league_cache.keys(), n=1, cutoff=0.7)
    if matches:
        return league_cache[matches[0]]

    return None

if __name__ == "__main__":
    asyncio.run(update_xg_cache())
