"""
NHL Data Fetcher - Using MoneyPuck and nhl-api-py
Fetches historical NHL game data for training the Regulation Sniper 1X2 model.

Data Sources:
1. MoneyPuck (https://moneypuck.com/data.htm) - Team stats with xG, GSAx
2. nhl-api-py - Official NHL API wrapper for schedules and game info
"""

import pandas as pd
import numpy as np
import requests
import os
from datetime import datetime, timedelta
from io import BytesIO


class NHLDataLoader:
    """Load NHL data from MoneyPuck and NHL API."""

    # MoneyPuck URLs
    TEAM_STATS_URL = "https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/teams.csv"
    GOALIE_STATS_URL = "https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv"
    ALL_GAMES_URL = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"

    def __init__(self):
        self.team_stats = {}
        self.goalie_stats = {}

    def get_advanced_stats(self, season='2024'):
        """
        Downloads latest xG and GSAx data from MoneyPuck.
        Returns team-level advanced stats.
        """
        print(f"📥 Downloading Advanced Stats (MoneyPuck {season})...")
        url = self.TEAM_STATS_URL.format(season=season)

        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()

            df = pd.read_csv(BytesIO(response.content))
            print(f"  ✓ Loaded {len(df)} team records")

            # Filter for 5v5 situation (most predictive for regulation outcome)
            if 'situation' in df.columns:
                df_5v5 = df[df['situation'] == '5on5'].copy()
            else:
                df_5v5 = df.copy()

            # Calculate xG/60 rates (normalized per 60 minutes)
            if 'iceTime' in df_5v5.columns and df_5v5['iceTime'].sum() > 0:
                df_5v5['xGF_60'] = df_5v5['xGoalsFor'] / (df_5v5['iceTime'] / 3600) * 60
                df_5v5['xGA_60'] = df_5v5['xGoalsAgainst'] / (df_5v5['iceTime'] / 3600) * 60
            else:
                # Fallback: use raw xG if no ice time
                df_5v5['xGF_60'] = df_5v5.get('xGoalsFor', 2.5)
                df_5v5['xGA_60'] = df_5v5.get('xGoalsAgainst', 2.5)

            # Key columns for the model
            key_cols = ['team', 'xGF_60', 'xGA_60']

            # Add flurry-adjusted xG if available (more accurate)
            if 'flurryAdjustedxGoalsFor' in df_5v5.columns:
                df_5v5['flurry_xGF'] = df_5v5['flurryAdjustedxGoalsFor']
                df_5v5['flurry_xGA'] = df_5v5['flurryAdjustedxGoalsAgainst']
                key_cols.extend(['flurry_xGF', 'flurry_xGA'])

            # Corsi and Fenwick (shot attempt metrics)
            if 'corsiPercentage' in df_5v5.columns:
                df_5v5['corsi_pct'] = df_5v5['corsiPercentage']
                key_cols.append('corsi_pct')

            # High danger metrics
            if 'highDangerxGoalsFor' in df_5v5.columns:
                df_5v5['hdxGF'] = df_5v5['highDangerxGoalsFor']
                df_5v5['hdxGA'] = df_5v5['highDangerxGoalsAgainst']
                key_cols.extend(['hdxGF', 'hdxGA'])

            # Select available columns
            available = [c for c in key_cols if c in df_5v5.columns]
            result = df_5v5[available].copy()

            self.team_stats[season] = result
            return result

        except Exception as e:
            print(f"  ✗ Error: {e}")
            return pd.DataFrame()

    def get_goalie_gsax(self, season='2024'):
        """
        Download goalie GSAx (Goals Saved Above Expected) data.
        """
        print(f"📥 Downloading Goalie GSAx (MoneyPuck {season})...")
        url = self.GOALIE_STATS_URL.format(season=season)

        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()

            df = pd.read_csv(BytesIO(response.content))
            print(f"  ✓ Loaded {len(df)} goalie records")

            # Filter for all situations
            if 'situation' in df.columns:
                df = df[df['situation'] == 'all'].copy()

            # Calculate GSAx
            if 'xGoals' in df.columns and 'goals' in df.columns:
                df['gsax'] = df['xGoals'] - df['goals']  # Expected - Actual = Saved
            elif 'goalsAboveExpected' in df.columns:
                df['gsax'] = -df['goalsAboveExpected']  # Inverse for goalies
            else:
                df['gsax'] = 0

            # Group by team (average of goalies weighted by time)
            if 'team' in df.columns and 'icetime' in df.columns:
                team_gsax = df.groupby('team').apply(
                    lambda x: np.average(x['gsax'], weights=x['icetime']) if x['icetime'].sum() > 0 else 0
                ).reset_index()
                team_gsax.columns = ['team', 'team_gsax']
            else:
                team_gsax = df.groupby('team')['gsax'].mean().reset_index()
                team_gsax.columns = ['team', 'team_gsax']

            self.goalie_stats[season] = team_gsax
            return team_gsax

        except Exception as e:
            print(f"  ✗ Error: {e}")
            return pd.DataFrame()

    def get_all_games(self):
        """
        Download all historical game-by-game data from MoneyPuck.
        This is the main data source for training.
        """
        print("📥 Downloading All Games (MoneyPuck)...")

        try:
            response = requests.get(self.ALL_GAMES_URL, timeout=300)
            response.raise_for_status()

            df = pd.read_csv(BytesIO(response.content))
            print(f"  ✓ Loaded {len(df)} team-game records")

            return df

        except Exception as e:
            print(f"  ✗ Error: {e}")
            return pd.DataFrame()


def get_nhl_schedule_from_api(start_date: str = None, end_date: str = None):
    """
    Fetch schedule using nhl-api-py library.
    """
    try:
        from nhl_api_py import NHLClient

        client = NHLClient()

        if not start_date:
            start_date = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
        if not end_date:
            end_date = (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d')

        schedule = client.schedule.get_schedule_by_date_range(start_date, end_date)

        games = []
        for day in schedule.get('gameWeek', schedule.get('dates', [])):
            for game in day.get('games', []):
                games.append({
                    'game_id': game.get('id'),
                    'date': game.get('gameDate', day.get('date')),
                    'home_team': game.get('homeTeam', {}).get('abbrev'),
                    'away_team': game.get('awayTeam', {}).get('abbrev'),
                    'home_score': game.get('homeTeam', {}).get('score'),
                    'away_score': game.get('awayTeam', {}).get('score'),
                    'game_state': game.get('gameState'),
                    'game_type': game.get('gameType')  # 2 = Regular
                })

        return pd.DataFrame(games)

    except ImportError:
        print("⚠️ nhl-api-py not installed. Run: pip install nhl-api-py")
        return pd.DataFrame()
    except Exception as e:
        print(f"  ✗ Error fetching schedule: {e}")
        return pd.DataFrame()


def process_games_to_training_data(games_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert MoneyPuck game-by-game data to training format.
    """
    print("\n🔄 Processing games to training format...")

    df = games_df.copy()

    # Filter regular season only
    if 'playoffGame' in df.columns:
        df = df[df['playoffGame'] == 0]

    # Split into home and away
    home = df[df['home_or_away'] == 'HOME'].copy()
    away = df[df['home_or_away'] == 'AWAY'].copy()

    # Select key columns for home
    home_cols = {
        'gameId': 'game_id',
        'season': 'season',
        'gameDate': 'date',
        'team': 'home_team',
        'opposingTeam': 'away_team',
        'goalsFor': 'home_goals',
        'goalsAgainst': 'away_goals',
        'xGoalsFor': 'home_xgf',
        'xGoalsAgainst': 'home_xga',
        'shotsOnGoalFor': 'home_sog',
        'corsiPercentage': 'home_corsi',
        'highDangerShotsFor': 'home_hd_shots',
        'highDangerxGoalsFor': 'home_hdxgf',
        'powerPlayGoalsFor': 'home_pp_goals',
        'powerPlayOpportunitiesFor': 'home_pp_opps',
        'faceOffsWonFor': 'home_fow',
        'faceOffsWonAgainst': 'home_fol'
    }

    available_home = {k: v for k, v in home_cols.items() if k in home.columns}
    home_data = home[[k for k in available_home.keys()]].copy()
    home_data.columns = [available_home[c] for c in home_data.columns]

    # Select key columns for away
    away_cols = {
        'gameId': 'game_id',
        'xGoalsFor': 'away_xgf',
        'xGoalsAgainst': 'away_xga',
        'shotsOnGoalFor': 'away_sog',
        'corsiPercentage': 'away_corsi',
        'highDangerShotsFor': 'away_hd_shots',
        'highDangerxGoalsFor': 'away_hdxgf',
        'powerPlayGoalsFor': 'away_pp_goals',
        'powerPlayOpportunitiesFor': 'away_pp_opps',
        'faceOffsWonFor': 'away_fow',
        'faceOffsWonAgainst': 'away_fol'
    }

    available_away = {k: v for k, v in away_cols.items() if k in away.columns}
    away_data = away[[k for k in available_away.keys()]].copy()
    away_data.columns = [available_away[c] for c in away_data.columns]

    # Merge home and away
    games = home_data.merge(away_data, on='game_id', how='inner')

    print(f"  ✓ Created {len(games)} games")

    return games


def calculate_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the 7 rolling features for the Regulation Sniper model.
    """
    print("\n📊 Calculating Rolling Features...")

    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    # Create team-centric view
    home_view = df[['date', 'home_team', 'home_goals', 'away_goals',
                    'home_xgf', 'home_xga', 'home_corsi', 'home_hdxgf',
                    'home_pp_goals', 'home_pp_opps']].copy()
    home_view.columns = ['date', 'team', 'gf', 'ga', 'xgf', 'xga', 'corsi', 'hdxgf', 'pp_goals', 'pp_opps']
    home_view['is_home'] = 1
    home_view['win'] = (home_view['gf'] > home_view['ga']).astype(int)

    away_view = df[['date', 'away_team', 'away_goals', 'home_goals',
                    'away_xgf', 'away_xga', 'away_corsi', 'away_hdxgf',
                    'away_pp_goals', 'away_pp_opps']].copy()
    away_view.columns = ['date', 'team', 'gf', 'ga', 'xgf', 'xga', 'corsi', 'hdxgf', 'pp_goals', 'pp_opps']
    away_view['is_home'] = 0
    away_view['win'] = (away_view['gf'] > away_view['ga']).astype(int)

    team_games = pd.concat([home_view, away_view]).sort_values(['team', 'date'])

    # Calculate GSAx per game: xGA - GA (what goalie saved above expected)
    team_games['gsax'] = team_games['xga'] - team_games['ga']

    # Calculate PP%
    team_games['pp_pct'] = np.where(
        team_games['pp_opps'] > 0,
        team_games['pp_goals'] / team_games['pp_opps'],
        0.2
    )

    # Rolling calculations
    def calc_rolling(group):
        shifted = group.shift(1)

        # xG Diff L10
        group['xgf_L10'] = shifted['xgf'].fillna(2.5).rolling(10, min_periods=3).mean()
        group['xga_L10'] = shifted['xga'].fillna(2.5).rolling(10, min_periods=3).mean()

        # GSAx L5
        group['gsax_L5'] = shifted['gsax'].fillna(0).rolling(5, min_periods=2).mean()

        # Special Teams L10
        group['pp_pct_L10'] = shifted['pp_pct'].fillna(0.2).rolling(10, min_periods=3).mean()

        # Corsi L10 (HDCF proxy)
        group['corsi_L10'] = shifted['corsi'].fillna(50).rolling(10, min_periods=3).mean()

        # Win Rate L10
        group['win_pct_L10'] = shifted['win'].fillna(0.5).rolling(10, min_periods=3).mean()

        # Rest days
        group['days_since_last'] = group['date'].diff().dt.days.fillna(3)

        return group

    team_games = team_games.groupby('team', group_keys=False).apply(calc_rolling)

    # Merge back to game level
    home_stats = team_games[team_games['is_home'] == 1].copy()
    home_stats = home_stats[['date', 'team', 'xgf_L10', 'xga_L10', 'gsax_L5',
                              'pp_pct_L10', 'corsi_L10', 'win_pct_L10', 'days_since_last']]
    home_stats.columns = ['date', 'home_team'] + ['home_' + c for c in home_stats.columns[2:]]

    away_stats = team_games[team_games['is_home'] == 0].copy()
    away_stats = away_stats[['date', 'team', 'xgf_L10', 'xga_L10', 'gsax_L5',
                              'pp_pct_L10', 'corsi_L10', 'win_pct_L10', 'days_since_last']]
    away_stats.columns = ['date', 'away_team'] + ['away_' + c for c in away_stats.columns[2:]]

    df = df.merge(home_stats, on=['date', 'home_team'], how='left')
    df = df.merge(away_stats, on=['date', 'away_team'], how='left')

    return df


def create_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the 7 final features for the Regulation Sniper 1X2 model.
    """
    print("\n🎯 Creating Model Features...")

    df = df.copy()

    # TARGET: 0=Home Win, 1=OT/Draw, 2=Away Win
    conditions = [
        (df['home_goals'] > df['away_goals']),
        (df['home_goals'] == df['away_goals']),
        (df['home_goals'] < df['away_goals'])
    ]
    df['target_1x2'] = np.select(conditions, [0, 1, 2])

    # Feature 1: xG Diff 5v5 L10 (~18%)
    df['xG_Diff_5v5_L10'] = df['home_xgf_L10'].fillna(2.5) - df['away_xgf_L10'].fillna(2.5)

    # Feature 2: GSAx Diff L5 (~16%)
    df['GSAx_Diff_L5'] = df['home_gsax_L5'].fillna(0) - df['away_gsax_L5'].fillna(0)

    # Feature 3: Special Teams Net (~12%)
    # PP + PK = PP% + (1 - opponent PP%)
    # Simplified: just use PP% difference for now
    df['Special_Teams_Net'] = df['home_pp_pct_L10'].fillna(0.2) - df['away_pp_pct_L10'].fillna(0.2)

    # Feature 4: Rest Diff (~10%)
    df['Rest_Diff'] = df['home_days_since_last'].clip(0, 7).fillna(3) - \
                      df['away_days_since_last'].clip(0, 7).fillna(3)

    # Feature 5: HDCF% L10 (~9%)
    df['HDCF_Pct_L10'] = df['home_corsi_L10'].fillna(50) / 100

    # Feature 6: Home Win Rate L10 (~8%)
    df['Home_Win_Pct_L10'] = df['home_win_pct_L10'].fillna(0.5)

    # Feature 7: Away Win Rate L10 (~8%)
    df['Away_Win_Pct_L10'] = df['away_win_pct_L10'].fillna(0.5)

    # Drop NaN rows (first few games per team)
    initial_len = len(df)
    df = df.dropna(subset=['xG_Diff_5v5_L10', 'GSAx_Diff_L5'])
    print(f"  ✓ Dropped {initial_len - len(df)} rows with NaN (early season games)")

    return df


def fetch_nhl_data():
    """Main function to fetch and process all NHL data."""
    print("=" * 60)
    print("🏒 NHL DATA FETCHER (MoneyPuck)")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "data", "processed", "nhl")
    os.makedirs(output_dir, exist_ok=True)

    loader = NHLDataLoader()

    # 1. Fetch all games
    games_raw = loader.get_all_games()

    if games_raw.empty:
        print("❌ Failed to fetch game data")
        return pd.DataFrame()

    # 2. Process to training format
    games = process_games_to_training_data(games_raw)

    if games.empty:
        print("❌ Failed to process games")
        return pd.DataFrame()

    # 3. Calculate rolling features
    games = calculate_rolling_features(games)

    # 4. Create final model features
    games = create_model_features(games)

    # 5. Save
    output_path = os.path.join(output_dir, "nhl_data.csv")
    games.to_csv(output_path, index=False)
    print(f"\n💾 Saved {len(games)} games to {output_path}")

    # Print summary
    print(f"\n📈 Target Distribution:")
    print(f"  Home Win: {(games['target_1x2'] == 0).sum()} ({(games['target_1x2'] == 0).mean()*100:.1f}%)")
    print(f"  OT/Draw:  {(games['target_1x2'] == 1).sum()} ({(games['target_1x2'] == 1).mean()*100:.1f}%)")
    print(f"  Away Win: {(games['target_1x2'] == 2).sum()} ({(games['target_1x2'] == 2).mean()*100:.1f}%)")

    print(f"\n✅ Data ready for training!")

    return games


if __name__ == "__main__":
    fetch_nhl_data()
