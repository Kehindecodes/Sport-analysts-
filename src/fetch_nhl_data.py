#!/usr/bin/env python3
"""
Fetch NHL game data from NHL API and MoneyPuck
Downloads historical games for 2022-2025 seasons
"""

import requests
import pandas as pd
import os
import time
from io import BytesIO

BASE_URL = 'https://api-web.nhle.com/v1'
TEAMS = ['TOR', 'BOS', 'FLA', 'NYR', 'CAR', 'NJD', 'TBL', 'OTT', 'DET', 'MTL',
         'BUF', 'PHI', 'PIT', 'NYI', 'WSH', 'CBJ', 'COL', 'DAL', 'VGK', 'EDM',
         'WPG', 'LAK', 'VAN', 'SEA', 'MIN', 'STL', 'NSH', 'CHI', 'ARI', 'CGY', 'ANA', 'SJS']

SEASONS = ['20222023', '20232024', '20242025']

def fetch_team_schedule(team, season):
    """Fetch a team's schedule for a season."""
    url = f'{BASE_URL}/club-schedule-season/{team}/{season}'
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"  Error fetching {team} {season}: {e}")
        return {}

def fetch_moneypuck_stats(season):
    """Fetch MoneyPuck team stats for a season."""
    year = season[:4]
    url = f'https://moneypuck.com/moneypuck/playerData/seasonSummary/{year}/regular/teams.csv'
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(BytesIO(r.content))
        # Filter for 5v5 situation (most important)
        if 'situation' in df.columns:
            df = df[df['situation'] == '5on5']
        return df
    except Exception as e:
        print(f"  Error fetching MoneyPuck {year}: {e}")
        return pd.DataFrame()

def main():
    print("=" * 60)
    print("🏒 NHL DATA FETCHER")
    print("=" * 60)

    all_games = []

    # 1. Fetch games from NHL API
    print("\n📥 Fetching game schedules from NHL API...")
    for season in SEASONS:
        print(f"\nSeason {season}:")
        for team in TEAMS:
            data = fetch_team_schedule(team, season)
            games = data.get('games', [])

            for game in games:
                if game.get('gameType') == 2 and game.get('gameState') == 'OFF':
                    all_games.append({
                        'game_id': game.get('id'),
                        'date': game.get('gameDate'),
                        'season': season,
                        'home_team': game.get('homeTeam', {}).get('abbrev'),
                        'away_team': game.get('awayTeam', {}).get('abbrev'),
                        'home_score': game.get('homeTeam', {}).get('score'),
                        'away_score': game.get('awayTeam', {}).get('score'),
                    })

            time.sleep(0.1)  # Rate limiting

        print(f"  Total games collected: {len(all_games)}")

    # Deduplicate
    if all_games:
        games_df = pd.DataFrame(all_games).drop_duplicates(subset=['game_id'])
        print(f"\n✅ Unique games: {len(games_df)}")
    else:
        print("❌ No games fetched")
        return

    # 2. Fetch MoneyPuck advanced stats
    print("\n📥 Fetching MoneyPuck advanced stats...")
    mp_stats = []
    for season in SEASONS:
        df = fetch_moneypuck_stats(season)
        if not df.empty:
            df['season'] = season
            mp_stats.append(df)
            print(f"  {season}: {len(df)} team records")

    if mp_stats:
        mp_df = pd.concat(mp_stats, ignore_index=True)
        print(f"  Total MoneyPuck records: {len(mp_df)}")

    # 3. Calculate target and save
    games_df['target_1x2'] = 0  # Home win
    games_df.loc[games_df['home_score'] == games_df['away_score'], 'target_1x2'] = 1  # OT
    games_df.loc[games_df['home_score'] < games_df['away_score'], 'target_1x2'] = 2  # Away win

    # Save
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed", "nhl")
    os.makedirs(output_dir, exist_ok=True)

    games_df.to_csv(os.path.join(output_dir, "nhl_games.csv"), index=False)
    if mp_stats:
        mp_df.to_csv(os.path.join(output_dir, "nhl_team_stats.csv"), index=False)

    print(f"\n💾 Saved to {output_dir}")
    print(f"\n📊 Target Distribution:")
    print(f"  Home Win: {(games_df['target_1x2'] == 0).sum()} ({(games_df['target_1x2'] == 0).mean()*100:.1f}%)")
    print(f"  OT/Draw:  {(games_df['target_1x2'] == 1).sum()} ({(games_df['target_1x2'] == 1).mean()*100:.1f}%)")
    print(f"  Away Win: {(games_df['target_1x2'] == 2).sum()} ({(games_df['target_1x2'] == 2).mean()*100:.1f}%)")

if __name__ == "__main__":
    main()
