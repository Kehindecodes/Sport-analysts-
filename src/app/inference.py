import pandas as pd
import joblib
import numpy as np
from datetime import datetime
import os
import difflib
from scipy.stats import poisson
import json

TEAM_ALIASES = {
    # Full Name -> Opponent Column Name
    "Manchester United": "Manchester Utd",
    "Man Utd": "Manchester Utd",
    "Wolverhampton Wanderers": "Wolves",
    "Wolves": "Wolves",
    "Tottenham Hotspur": "Tottenham",
    "Spurs": "Tottenham",
    "Brighton & Hove Albion": "Brighton",
    "Brighton": "Brighton",
    "West Ham United": "West Ham",
    "West Ham": "West Ham",
    "Newcastle United": "Newcastle Utd",
    "Newcastle": "Newcastle Utd",
    "Nottingham Forest": "Nott'ham Forest",
    "Luton Town": "Luton Town",
    "Sheffield United": "Sheffield Utd"
}


class ShotPredictor:
    def __init__(self, model_path=None, data_path=None, pass_model_path=None, pass_data_path=None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        if model_path is None:
            shot_model_path = os.path.join(base_dir, "models", "shot_prediction_model.pkl")
        else:
            shot_model_path = model_path

        if data_path is None:
            shot_data_path = os.path.join(base_dir, "data", "processed", "training_data.csv")
        else:
            shot_data_path = data_path

        if pass_model_path is None:
            pass_model_path = os.path.join(base_dir, "models", "pass_prediction_model.pkl")
        if pass_data_path is None:
            pass_data_path = os.path.join(base_dir, "data", "processed", "training_data_passes.csv")

        btts_model_path = os.path.join(base_dir, "models", "btts_model.pkl")
        goals_model_path = os.path.join(base_dir, "models", "goals_model.pkl")
        schedule_path = os.path.join(base_dir, "data", "processed", "training_data_btts.csv")
        goals_data_path = os.path.join(base_dir, "data", "processed", "training_data_goals.csv")
        # We might need possession stats too, but let's see if we can do without or load it
        poss_path = os.path.join(base_dir, "data", "raw", "team_possession_stats.csv")

        print(f"Loading shot model from {shot_model_path}...")
        try:
            self.shot_model = joblib.load(shot_model_path)
            self.shot_data = pd.read_csv(shot_data_path)
            self.shot_data['date'] = pd.to_datetime(self.shot_data['date'])
            self.data = self.shot_data
            print("Shot model and data loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error loading shot resources: {e}")
            self.shot_model = None
            self.shot_data = None
            self.data = None
        self.corners_model = None

        print(f"Loading pass model from {pass_model_path}...")
        try:
            self.pass_model = joblib.load(pass_model_path)
            self.pass_data = pd.read_csv(pass_data_path)
            self.pass_data['date'] = pd.to_datetime(self.pass_data['date'])
            print("Pass model and data loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error loading pass resources: {e}")
            self.pass_model = None
            self.pass_data = None

        print(f"Loading BTTS model from {btts_model_path}...")
        try:
            self.btts_model = joblib.load(btts_model_path)
            self.schedule = pd.read_csv(schedule_path)
            self.schedule['date'] = pd.to_datetime(self.schedule['date'])
            # Filter completed matches
            self.schedule = self.schedule[self.schedule['home_score'].notna()]
            print("BTTS model and schedule loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error loading BTTS resources: {e}")
            self.btts_model = None
            self.schedule = None

        print(f"Loading Goals model from {goals_model_path}...")
        try:
            self.goals_model = joblib.load(goals_model_path)
            self.goals_data = pd.read_csv(goals_data_path)
            self.goals_data['date'] = pd.to_datetime(self.goals_data['date'])
            print("Goals model and data loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error loading Goals resources: {e}")
            self.goals_model = None
            self.goals_data = None

        # Load Asian Handicap model
        asian_handicap_model_path = os.path.join(base_dir, "models", "asian_handicap_model.pkl")
        asian_handicap_data_path = os.path.join(base_dir, "data", "processed", "training_data_asian_handicap.csv")

        print(f"Loading Asian Handicap model from {asian_handicap_model_path}...")
        try:
            self.asian_handicap_model = joblib.load(asian_handicap_model_path)
            self.asian_handicap_data = pd.read_csv(asian_handicap_data_path)
            self.asian_handicap_data['date'] = pd.to_datetime(self.asian_handicap_data['date'])
            print("Asian Handicap model loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error loading Asian Handicap resources: {e}")
            self.asian_handicap_model = None
            self.asian_handicap_data = None

    def _find_best_match(self, name, candidates, cutoff=0.6):
        """Finds the best fuzzy match for a name in a list of candidates."""
        # 1. Check aliases
        if name in TEAM_ALIASES:
            alias = TEAM_ALIASES[name]
            # Verify alias is in candidates (optional, but good for safety)
            # For now, just return alias if it's a known mapping
            # But better to check if alias is actually in candidates to be sure
            # Let's assume alias maps to the canonical name in the data
            # But wait, 'team' col might have 'Manchester United' and 'opponent' 'Manchester Utd'
            # So we should check if the alias is in candidates.
            matches = difflib.get_close_matches(alias, candidates, n=1, cutoff=0.8)
            if matches:
                return matches[0]

        # 2. Direct fuzzy match
        matches = difflib.get_close_matches(name, candidates, n=1, cutoff=cutoff)
        if matches:
            return matches[0]
        return None


    def get_latest_stats(self, player_name, team_name, opponent_name, date_str, is_home=1, league=None):
        if self.data is None:
            return None

        target_date = pd.to_datetime(date_str)

        # Infer season from date (Simple logic: Aug-May is a season)
        # For simplicity, let's assume the season column in data is formatted like "2526" or similar
        # Or we can just filter by date range if we knew season start/end.
        # Better: Filter by the season of the target date.
        # If date is 2025-11-29, it's likely 25/26 season.
        # Let's try to match the season column in the data.
        # If we can't easily infer, we can filter past_data to be within the last 365 days?
        # Or better: The user requirement says "current season (25/26)".
        # So we should filter for season="2526" if the date is in that range.
        # Let's assume the data has a 'season' column and we want to use the season of the latest available data
        # OR we filter past_data to only include rows from the SAME season as the target_date.

        # Let's try to find the season for the target date from the data itself if possible,
        # or just use the season of the most recent match in past_data as the "current" season.

        past_data = self.data[self.data['date'] < target_date]

        if past_data.empty:
            print(f"Warning: No data found before {date_str}. Using most recent data available.")
            past_data = self.data

        # Filter for current season only (based on the latest date in past_data)
        if not past_data.empty and 'season' in past_data.columns:
            latest_date_in_past = past_data['date'].max()
            # Find the season corresponding to this date
            # We can find the row with this date and get the season
            latest_season = past_data.loc[past_data['date'] == latest_date_in_past, 'season'].iloc[0]
            past_data = past_data[past_data['season'] == latest_season]


        # 1. Player Stats (Avg_Shots_per_90_L5, pos, Is_Starter)
        player_rows = past_data[past_data['player'] == player_name].sort_values('date', ascending=False)
        if player_rows.empty:
            print(f"Player {player_name} not found.")
            return None

        latest_player_row = player_rows.iloc[0]

        # Infer Is_Starter from season stats
        # Calculate start percentage in the current season (past_data is already filtered for season)
        # We need to count matches where min > 45 (proxy for start) vs total matches
        season_matches = player_rows.shape[0]
        season_starts = player_rows[player_rows['min'] > 45].shape[0]
        is_starter_inferred = 1 if (season_starts / season_matches) > 0.5 else 0

        # Lookup Is_Penalty_Taker
        # Check if they have taken a penalty in the filtered past_data
        season_pk_att = player_rows['Performance_PKatt'].sum()
        is_penalty_taker = 1 if season_pk_att > 0 else 0


        # 2. Team Stats (Team_xG_Avg_L5, Team_Poss_Avg_L5)
        # We can get this from the player's row if they played for the same team, or look up the team specifically
        # Looking up team specifically is safer in case player transferred or we want team form independent of player

        # Fuzzy match team name
        unique_teams = self.data['team'].unique().astype(str)
        matched_team_name = self._find_best_match(team_name, unique_teams)

        if matched_team_name:
             print(f"Matched team '{team_name}' to '{matched_team_name}'")
             team_name = matched_team_name
        else:
             print(f"Warning: Could not find fuzzy match for team '{team_name}'")

        team_rows = past_data[past_data['team'] == team_name].sort_values('date', ascending=False)
        if team_rows.empty:
            # Try finding team in opponent column? No, 'team' column should have it.
            print(f"Team {team_name} not found.")
            return None
        latest_team_row = team_rows.iloc[0]

        # 3. Opponent Stats (Opponent_GA_Avg_L5, Opponent_Pressing_Avg_L5)
        # We need the opponent's stats. In our training data, 'Opponent_GA_Avg_L5' is the GA of the opponent *in that match*.
        # So we need to find the *opponent team's* recent form.
        # We can look up 'Arsenal' in the 'team' column, and calculate their GA avg?
        # Our training data has 'Opponent_GA_Avg_L5' pre-calculated.
        # Let's find the most recent match where 'opponent' was the requested opponent_name.

        # Fuzzy match opponent name
        unique_opponents = self.data['opponent'].unique().astype(str)
        matched_opp_name = self._find_best_match(opponent_name, unique_opponents)

        if matched_opp_name:
             print(f"Matched opponent '{opponent_name}' to '{matched_opp_name}'")
             opponent_name = matched_opp_name
        else:
             print(f"Warning: Could not find fuzzy match for opponent '{opponent_name}'")

        opp_rows = past_data[past_data['opponent'] == opponent_name].sort_values('date', ascending=False)
        if opp_rows.empty:
             print(f"Opponent {opponent_name} not found in history.")
             return None
        latest_opp_row = opp_rows.iloc[0]

        # Construct Feature Vector
        features = {
            'Avg_Shots_per_90_L5': latest_player_row['Avg_Shots_per_90_L5'],
            'pos': latest_player_row['pos'],
            'Is_Starter': is_starter_inferred,
            'Team_xG_Avg_L5': latest_team_row['Team_xG_Avg_L5'],
            'Team_Poss_Avg_L5': latest_team_row['Team_Poss_Avg_L5'],
            'Opponent_GA_Avg_L5': latest_opp_row['Opponent_GA_Avg_L5'],
            'Opponent_Pressing_Avg_L5': latest_opp_row['Opponent_Pressing_Avg_L5'],
            'Is_Home': is_home,
            'Is_Penalty_Taker': is_penalty_taker,
            'league': league if league else (latest_player_row['league'] if 'league' in latest_player_row else 'ENG-Premier League')
        }

        return pd.DataFrame([features])

    def get_pass_features(self, player_name, team_name, opponent_name, date_str, is_home=1, expected_mins=90, league=None):
        if self.pass_data is None:
            return None

        target_date = pd.to_datetime(date_str)
        past_data = self.pass_data[self.pass_data['date'] < target_date]

        if past_data.empty:
            print(f"Warning: No pass data found before {date_str}. Using most recent data available.")
            past_data = self.pass_data

        # Filter for current season
        if not past_data.empty and 'season' in past_data.columns:
            latest_date_in_past = past_data['date'].max()
            latest_season = past_data.loc[past_data['date'] == latest_date_in_past, 'season'].iloc[0]
            past_data = past_data[past_data['season'] == latest_season]

        # Player Stats
        player_rows = past_data[past_data['player'] == player_name].sort_values('date', ascending=False)
        if player_rows.empty:
            print(f"Player {player_name} not found in pass data.")
            return None
        latest_player_row = player_rows.iloc[0]

        # Team Stats
        unique_teams = self.pass_data['team'].unique().astype(str)
        matched_team_name = self._find_best_match(team_name, unique_teams)
        if matched_team_name:
            print(f"Matched team '{team_name}' to '{matched_team_name}' for pass data.")
            team_name = matched_team_name
        else:
            print(f"Warning: Could not find fuzzy match for team '{team_name}' in pass data.")

        team_rows = past_data[past_data['team'] == team_name].sort_values('date', ascending=False)
        if team_rows.empty:
            print(f"Team {team_name} not found in pass data.")
            return None
        latest_team_row = team_rows.iloc[0]

        # Opponent Stats
        unique_opponents = self.pass_data['opponent'].unique().astype(str)
        matched_opp_name = self._find_best_match(opponent_name, unique_opponents)
        if matched_opp_name:
            print(f"Matched opponent '{opponent_name}' to '{matched_opp_name}' for pass data.")
            opponent_name = matched_opp_name
        else:
            print(f"Warning: Could not find fuzzy match for opponent '{opponent_name}' in pass data.")

        opp_rows = past_data[past_data['opponent'] == opponent_name].sort_values('date', ascending=False)
        if opp_rows.empty:
             print(f"Opponent {opponent_name} not found in pass data.")
             return None
        latest_opp_row = opp_rows.iloc[0]

        features = {
            'avg_passes_last5_per90': latest_player_row['avg_passes_last5_per90'],
            'expected_mins': expected_mins,
            'team_possession_last5': latest_team_row['team_possession_last5'],
            'team_short_long_ratio': latest_team_row['team_short_long_ratio'],
            'opp_ppda_last5': latest_opp_row['opp_ppda_last5'],
            'opp_def_line_height': latest_opp_row['opp_def_line_height'],
            'home_game': is_home,
            'is_playmaker': latest_player_row['is_playmaker'],
            'pos': latest_player_row['pos'],
            'league': league if league else (latest_player_row['league'] if 'league' in latest_player_row else 'ENG-Premier League')
        }
        return pd.DataFrame([features])

    def predict(self, player_name, team_name, opponent_name, date_str, is_home=1, league=None):
        if self.shot_model is None:
            return None

        input_df = self.get_latest_stats(player_name, team_name, opponent_name, date_str, is_home=is_home, league=league)
        if input_df is None:
            return None


        # Predict
        mean_pred = self.shot_model.predict(input_df)[0]

        # Poisson Calibration
        from scipy.stats import poisson

        lower = poisson.ppf(0.10, mean_pred)   # 80% interval
        upper = poisson.ppf(0.90, mean_pred)
        if np.isnan(lower): lower = 0

        over25 = 1 - poisson.cdf(2, mean_pred)
        over35 = 1 - poisson.cdf(3, mean_pred)
        over45 = 1 - poisson.cdf(4, mean_pred)
        prob_0 = poisson.pmf(0, mean_pred)

        return {
            "mean_pred": mean_pred,
            "lower_bound": int(lower),
            "upper_bound": int(upper),
            "prob_0": prob_0,
            "prob_over_2_5": over25,
            "prob_over_3_5": over35,
            "prob_over_4_5": over45
        }

    def predict_passes(self, player_name, team_name, opponent_name, date_str, is_home=1, expected_mins=90, league=None):
        if self.pass_model is None:
            return None

        input_df = self.get_pass_features(player_name, team_name, opponent_name, date_str, is_home, expected_mins, league)
        if input_df is None:
            return None

        mean_pred = self.pass_model.predict(input_df)[0]

        # Poisson Calibration for passes?
        # Passes are also count data, so Poisson is appropriate.
        # But ranges are much larger (e.g. 50 passes).
        # Intervals might be wide.

        from scipy.stats import poisson
        lower = poisson.ppf(0.10, mean_pred)
        upper = poisson.ppf(0.90, mean_pred)
        if np.isnan(lower): lower = 0

        # Probabilities for passes?
        # Maybe Over 30, 50, 70?
        over30 = 1 - poisson.cdf(30, mean_pred)
        over50 = 1 - poisson.cdf(50, mean_pred)
        over70 = 1 - poisson.cdf(70, mean_pred)

        return {
            "mean_pred": mean_pred,
            "lower_bound": int(lower),
            "upper_bound": int(upper),
            "prob_over_30": over30,
            "prob_over_50": over50,
            "prob_over_70": over70
        }

    def get_teams(self, season="2526", league=None):
        """Returns a list of unique teams for the specified season and optional league."""
        # Prioritize self.schedule as it contains multi-league data
        if self.schedule is not None:
            df = self.schedule
        elif self.data is not None:
            df = self.data
        else:
            return []

        # Filter by league first if provided
        if league and 'league' in df.columns:
            df = df[df['league'] == league]

        # Check if season column exists
        if 'season' not in df.columns:
            # Fallback
            if 'team' in df.columns:
                teams = df['team'].unique()
            elif 'home_team' in df.columns:
                teams = pd.concat([df['home_team'], df['away_team']]).unique()
            else:
                return []
            return sorted(teams.tolist())

        # Filter by season
        # Handle float/string mismatch (e.g. 2526.0 vs "2526")
        # Convert column to string and strip .0
        df_season_str = df['season'].astype(str).str.replace(r'\.0$', '', regex=True)
        target_season_str = str(season).replace('.0', '')
        df = df[df_season_str == target_season_str]

        if 'team' in df.columns:
            teams = df['team'].unique()
        elif 'home_team' in df.columns:
            teams = pd.concat([df['home_team'], df['away_team']]).unique()
        else:
            teams = []

        return sorted(teams.tolist())

    def get_player_team(self, player_name):
        """Returns the most recent team for a given player."""
        if self.data is None:
            return None

        # Filter for player
        player_rows = self.data[self.data['player'] == player_name].sort_values('date', ascending=False)

        if player_rows.empty:
            # Try fuzzy match?
            unique_players = self.data['player'].unique().astype(str)
            matched_name = self._find_best_match(player_name, unique_players)
            if matched_name:
                player_rows = self.data[self.data['player'] == matched_name].sort_values('date', ascending=False)
            else:
                return None

        # Return the team from the most recent match
        return player_rows.iloc[0]['team']

    def _get_team_history(self, team_name, date):
        """Returns past matches for a team before a given date."""
        if self.schedule is None:
            return pd.DataFrame()

        # Filter matches involving the team
        matches = self.schedule[
            ((self.schedule['home_team'] == team_name) | (self.schedule['away_team'] == team_name)) &
            (self.schedule['date'] < date)
        ].copy()

        matches = matches.sort_values('date', ascending=False)

        # Normalize
        # We want: date, opponent, goals_for, goals_against, xg_for, xg_against, btts, is_home, clean_sheet

        def normalize(row):
            is_home = 1 if row['home_team'] == team_name else 0
            if is_home:
                goals_for = row['home_score']
                goals_against = row['away_score']
                xg_for = row['home_xg']
                xg_against = row['away_xg']
                opponent = row['away_team']
            else:
                goals_for = row['away_score']
                goals_against = row['home_score']
                xg_for = row['away_xg']
                xg_against = row['home_xg']
                opponent = row['home_team']

            btts = 1 if (goals_for > 0 and goals_against > 0) else 0
            clean_sheet = 1 if goals_against == 0 else 0

            return pd.Series({
                'date': row['date'],
                'opponent': opponent,
                'goals_for': goals_for,
                'goals_against': goals_against,
                'xg_for': xg_for,
                'xg_against': xg_against,
                'btts': btts,
                'is_home': is_home,
                'clean_sheet': clean_sheet
            })

        if matches.empty:
            return pd.DataFrame()

        return matches.apply(normalize, axis=1)

    def get_btts_features(self, home_team, away_team, date_str, league=None):
        if self.schedule is None:
            return None

        target_date = pd.to_datetime(date_str)

        # Get History
        home_history = self._get_team_history(home_team, target_date)
        away_history = self._get_team_history(away_team, target_date)

        if home_history.empty or away_history.empty:
            print("Not enough history for BTTS prediction.")
            pass

        # Calculate Features
        # Defaults (League Averages approx)
        avg_xg = 1.35
        avg_xga = 1.35
        avg_btts = 0.52
        avg_goals = 1.4
        avg_fts = 0.25  # Fail to score ~25%

        # Core features
        home_xg_last5 = home_history.head(5)['xg_for'].mean() if not home_history.empty else avg_xg
        away_xga_last5 = away_history.head(5)['xg_against'].mean() if not away_history.empty else avg_xga
        home_btts_last10 = home_history.head(10)['btts'].mean() if not home_history.empty else avg_btts

        # Away BTTS in away games
        away_away_history = away_history[away_history['is_home'] == 0]
        away_btts_last5_away = away_away_history.head(5)['btts'].mean() if not away_away_history.empty else avg_btts

        # Possession diff (placeholder - would need possession data)
        home_poss_diff_last5 = 0

        # NEW: Reverse Metrics
        home_xga_last5 = home_history.head(5)['xg_against'].mean() if not home_history.empty else avg_xga
        away_xg_last5 = away_history.head(5)['xg_for'].mean() if not away_history.empty else avg_xg

        # NEW: Fail to Score rates
        if not home_history.empty:
            home_fts = (home_history.head(5)['goals_for'] == 0).mean()
        else:
            home_fts = avg_fts

        if not away_history.empty:
            away_fts = (away_history.head(5)['goals_for'] == 0).mean()
        else:
            away_fts = avg_fts

        # NEW: Goals Against (conceding trends)
        home_goals_against = home_history.head(5)['goals_against'].mean() if not home_history.empty else avg_goals
        away_goals_against = away_history.head(5)['goals_against'].mean() if not away_history.empty else avg_goals

        features = {
            # Core features
            'is_home': 1,
            'home_xg_last5_avg': home_xg_last5,
            'away_xga_last5_avg': away_xga_last5,
            'home_btts_last10_pct': home_btts_last10,
            'away_btts_last5_away_pct': away_btts_last5_away,
            'home_possession_diff_last5': home_poss_diff_last5,

            # Reverse Metrics
            'home_xga_last5_avg': home_xga_last5,
            'away_xg_last5_avg': away_xg_last5,

            # Fail to Score metrics
            'home_fts_last5_pct': home_fts,
            'away_fts_last5_pct': away_fts,

            # Goals Against
            'home_goals_against_last5': home_goals_against,
            'away_goals_against_last5': away_goals_against,

            # League
            'league': league if league else 'ENG-Premier League'
        }

        return pd.DataFrame([features])

    def predict_btts(self, home_team, away_team, date_str, league=None):
        if self.btts_model is None:
            return None

        # Fuzzy match teams if needed?
        # Assuming inputs are clean or we use _find_best_match
        # Let's use _find_best_match against schedule teams
        if self.schedule is not None:
            unique_teams = pd.concat([self.schedule['home_team'], self.schedule['away_team']]).unique().astype(str)
            matched_home = self._find_best_match(home_team, unique_teams)
            if matched_home: home_team = matched_home

            matched_away = self._find_best_match(away_team, unique_teams)
            if matched_away: away_team = matched_away

        input_df = self.get_btts_features(home_team, away_team, date_str, league=league)
        if input_df is None:
            return None

        # Predict
        # XGBoost predict returns class (0 or 1). predict_proba returns [prob_0, prob_1]
        prob_btts = self.btts_model.predict_proba(input_df)[0][1]

        return {
            "btts_prob": prob_btts,
            "btts_yes": prob_btts > 0.5 # Simple threshold
        }

    def get_goals_features(self, home_team, away_team, date_str, league=None):
        # 1. Get history for Home Team
        home_history = self._get_team_history(home_team, date_str)
        # 2. Get history for Away Team
        away_history = self._get_team_history(away_team, date_str)

        if home_history.empty or away_history.empty:
            return None

        # Calculate Rolling Features (Last 6 for xG, Last 5 for Goals/CS)
        def get_avg(df, col, window):
            return df[col].head(window).mean() if not df.empty else 1.5

        def get_std(df, col, window):
            return df[col].head(window).std() if len(df) >= 2 else 0.0

        # Home Stats
        h_xg_last = get_avg(home_history, 'xg_for', 6)
        h_xga_last = get_avg(home_history, 'xg_against', 6)
        h_goals_last = get_avg(home_history, 'goals_for', 5)
        h_goals_std = get_std(home_history, 'goals_for', 5)

        # Clean sheets: opp_goals == 0
        h_cs_last5 = home_history.head(5)[home_history.head(5)['goals_against'] == 0].shape[0]

        # Away Stats
        a_xg_last = get_avg(away_history, 'xg_for', 6)
        a_xga_last = get_avg(away_history, 'xg_against', 6)
        a_goals_last = get_avg(away_history, 'goals_for', 5)
        a_goals_std = get_std(away_history, 'goals_for', 5)
        a_cs_last5 = away_history.head(5)[away_history.head(5)['goals_against'] == 0].shape[0]

        # H2H Total Goals
        h2h = home_history[home_history['opponent'] == away_team]

        if not h2h.empty:
            h2h_goals = h2h.head(5).apply(lambda x: x['goals_for'] + x['goals_against'], axis=1).mean()
        else:
            h2h_goals = 2.5 # Default fallback

        # Referee
        if self.goals_data is not None:
             ref_avg = self.goals_data['total_goals'].mean()
        else:
             ref_avg = 2.5

        # Combined
        combined_xg = h_xg_last + a_xg_last
        combined_xga = h_xga_last + a_xga_last
        combined_cs = h_cs_last5 + a_cs_last5

        # NEW: Match Volatility
        match_volatility = (h_goals_std if not np.isnan(h_goals_std) else 0) + \
                           (a_goals_std if not np.isnan(a_goals_std) else 0)

        # NEW: Efficiency (goals / xG) - capped to avoid division issues
        h_efficiency = h_goals_last / max(h_xg_last, 0.1)
        a_efficiency = a_goals_last / max(a_xg_last, 0.1)

        features = {
            'home_xg_last': h_xg_last,
            'away_xg_last': a_xg_last,
            'home_xga_last': h_xga_last,
            'away_xga_last': a_xga_last,
            'home_goals_last': h_goals_last,
            'away_goals_last': a_goals_last,
            'total_goals_h2h_last5': h2h_goals,
            'is_home': 1,
            'referee_avg_goals': ref_avg,
            'combined_clean_sheets_last5': combined_cs,
            'combined_xg': combined_xg,
            'combined_xga': combined_xga,
            # NEW Features
            'match_volatility': match_volatility,
            'home_efficiency': h_efficiency,
            'away_efficiency': a_efficiency,
            'league': league if league else 'ENG-Premier League'
        }

        return pd.DataFrame([features])

    def predict_corners(self, team, opponent, is_home, date, league):
        """
        Predict the number of corners for a team.
        """
        # Load model if not loaded
        if self.corners_model is None:
            model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "corners_model.pkl")
            if os.path.exists(model_path):
                self.corners_model = joblib.load(model_path)
            else:
                raise FileNotFoundError(f"Corners model not found at {model_path}")

        data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed", "training_data_corners.csv")
        if not os.path.exists(data_path):
             raise FileNotFoundError("Training data for corners not found.")

        df = pd.read_csv(data_path)
        df['date'] = pd.to_datetime(df['date'])

        # Get Team Stats (Latest)
        team_stats = df[df['team'] == team].sort_values('date').iloc[-1] if not df[df['team'] == team].empty else None

        # Get Opponent Stats (Latest)
        opp_stats = df[df['team'] == opponent].sort_values('date').iloc[-1] if not df[df['team'] == opponent].empty else None

        if team_stats is None or opp_stats is None:
             # Fallback to averages if team not found
             # This is a simplification. Ideally we handle new teams better.
             mean = 5.0
             return {
                'predicted_corners': float(mean),
                'prob_over_5_5': 0.5,
                'prob_over_8_5': 0.2,
                'prob_over_9_5': 0.1,
                'prob_over_10_5': 0.05,
                'lower_bound': 2,
                'upper_bound': 8
             }

        if opp_stats['is_home'] == 1:
            opp_corners_conceded = opp_stats['home_corners_conceded_last5']
        else:
            opp_corners_conceded = opp_stats['away_corners_conceded_last5']

        team_shots_on_target = team_stats['team_shots_on_target']
        team_possession = team_stats['team_possession']
        team_crosses = team_stats['team_crosses']


        if team_stats['is_home'] == 1:
            team_goals_last5 = team_stats['home_goals_last5']
        else:
            team_goals_last5 = team_stats['away_goals_last5']

        if opp_stats['is_home'] == 1:
            opp_goals_last5 = opp_stats['home_goals_last5']
        else:
            opp_goals_last5 = opp_stats['away_goals_last5']

        implied_total_goals = (team_goals_last5 + opp_goals_last5) / 2
        goal_supremacy = team_goals_last5 - opp_goals_last5

        # Prepare input vector
        input_data = pd.DataFrame([{
            'opp_corners_conceded': opp_corners_conceded,
            'team_shots_on_target': team_shots_on_target,
            'implied_total_goals': implied_total_goals,
            'goal_supremacy': goal_supremacy,
            'team_possession': team_possession,
            'team_crosses': team_crosses,
            'is_home': 1 if is_home else 0
        }])

        prediction = self.corners_model.predict(input_data)[0]

        # Poisson Probabilities
        mean = prediction
        # Common corner lines: 5.5, 8.5, 9.5, 10.5
        prob_over_5_5 = 1 - poisson.cdf(5, mean)
        prob_over_8_5 = 1 - poisson.cdf(8, mean)
        prob_over_9_5 = 1 - poisson.cdf(9, mean)
        prob_over_10_5 = 1 - poisson.cdf(10, mean)

        # 80% likely range
        low = max(0, int(poisson.ppf(0.10, mean)))
        high = int(poisson.ppf(0.90, mean))

        return {
            'predicted_corners': float(mean),
            'prob_over_5_5': float(prob_over_5_5),
            'prob_over_8_5': float(prob_over_8_5),
            'prob_over_9_5': float(prob_over_9_5),
            'prob_over_10_5': float(prob_over_10_5),
            'lower_bound': int(low),
            'upper_bound': int(high)
        }

    def predict_goals(self, home_team, away_team, date_str, league=None):
        if self.goals_model is None:
            return None

        # Fuzzy match
        if self.schedule is not None:
             unique_teams = pd.concat([self.schedule['home_team'], self.schedule['away_team']]).unique().astype(str)
             matched_home = self._find_best_match(home_team, unique_teams)
             if matched_home: home_team = matched_home
             matched_away = self._find_best_match(away_team, unique_teams)
             if matched_away: away_team = matched_away

        features = self.get_goals_features(home_team, away_team, date_str, league)
        if features is None:
            return None

        # Prepare DataFrame - must match training feature order
        feature_order = [
            'home_xg_last', 'away_xg_last',
            'home_xga_last', 'away_xga_last',
            'home_goals_last', 'away_goals_last',
            'total_goals_h2h_last5',
            'is_home',
            'referee_avg_goals',
            'combined_clean_sheets_last5',
            'combined_xg', 'combined_xga',
            'match_volatility',
            'home_efficiency',
            'away_efficiency',
            'league'
        ]

        # Ensure columns exist (fill missing with 0 if any, though get_goals_features should provide all)
        for col in feature_order:
            if col not in features.columns:
                features[col] = 0

        X = features[feature_order]

        predicted_goals = self.goals_model.predict(X)[0]

        # Poisson Probabilities
        mean = predicted_goals
        prob_over_2_5 = 1 - poisson.cdf(2, mean)
        prob_over_3_5 = 1 - poisson.cdf(3, mean)

        # 80% likely range
        low = max(0, int(poisson.ppf(0.10, mean)))
        high = int(poisson.ppf(0.90, mean))

        return {
            'predicted_goals': float(mean),
            'prob_over_2_5': float(prob_over_2_5),
            'prob_over_3_5': float(prob_over_3_5),
            'lower_bound': int(low),
            'upper_bound': int(high)
        }

    def get_asian_handicap_features(self, home_team, away_team, date_str, league=None):
        """Calculate features for Asian Handicap prediction."""
        if self.schedule is None:
            return None

        target_date = pd.to_datetime(date_str)

        # Get History
        home_history = self._get_team_history(home_team, target_date)
        away_history = self._get_team_history(away_team, target_date)

        if home_history.empty or away_history.empty:
            print("Not enough history for Asian Handicap prediction.")
            return None

        # Calculate features - matching training data structure
        def get_avg(df, col, window):
            return df[col].head(window).mean() if not df.empty else 0

        def get_std(df, col, window):
            return df[col].head(window).std() if len(df) >= 2 else 0

        # Home Stats
        home_xg_last6 = get_avg(home_history, 'xg_for', 6)
        home_xga_last6 = get_avg(home_history, 'xg_against', 6)
        home_goals_last5 = get_avg(home_history, 'goals_for', 5)
        home_ga_last5 = get_avg(home_history, 'goals_against', 5)
        home_goals_std = get_std(home_history, 'goals_for', 5)

        # Calculate goal diff trend for home
        home_history['goal_diff'] = home_history['goals_for'] - home_history['goals_against']
        home_goal_diff_last5 = get_avg(home_history, 'goal_diff', 5)
        home_xg_diff_last6 = home_xg_last6 - home_xga_last6
        home_form_last3 = get_avg(home_history.head(3), 'goal_diff', 3)

        # Away Stats
        away_xg_last6 = get_avg(away_history, 'xg_for', 6)
        away_xga_last6 = get_avg(away_history, 'xg_against', 6)
        away_goals_last5 = get_avg(away_history, 'goals_for', 5)
        away_ga_last5 = get_avg(away_history, 'goals_against', 5)
        away_goals_std = get_std(away_history, 'goals_for', 5)

        # Calculate goal diff trend for away
        away_history['goal_diff'] = away_history['goals_for'] - away_history['goals_against']
        away_goal_diff_last5 = get_avg(away_history, 'goal_diff', 5)
        away_xg_diff_last6 = away_xg_last6 - away_xga_last6
        away_form_last3 = get_avg(away_history.head(3), 'goal_diff', 3)

        # Difference Features
        xg_diff_rolling = home_xg_diff_last6 - away_xg_diff_last6
        goals_diff_rolling = home_goal_diff_last5 - away_goal_diff_last5
        form_diff = home_form_last3 - away_form_last3
        attack_diff = home_goals_last5 - away_ga_last5
        defense_diff = away_goals_last5 - home_ga_last5
        volatility_combined = (home_goals_std if not np.isnan(home_goals_std) else 0) + \
                              (away_goals_std if not np.isnan(away_goals_std) else 0)

        features = {
            'xg_diff_rolling': xg_diff_rolling,
            'form_diff': form_diff,
            'goals_diff_rolling': goals_diff_rolling,
            'attack_diff': attack_diff,
            'defense_diff': defense_diff,
            'volatility_combined': volatility_combined,
            'home_xg_last6': home_xg_last6,
            'away_xg_last6': away_xg_last6,
            'home_goals_last5': home_goals_last5,
            'away_goals_last5': away_goals_last5,
            'is_home': 1,
            'league': league if league else 'ENG_Premier_League'
        }

        return pd.DataFrame([features])

    def predict_asian_handicap(self, home_team, away_team, date_str, handicap_line=0, league=None):
        """
        Predict the Asian Handicap outcome.

        Args:
            home_team: Home team name
            away_team: Away team name
            date_str: Match date
            handicap_line: The bookmaker's handicap line (e.g., -1.5 for home, +1.5 for away)
            league: League name

        Returns:
            dict with predicted margin, edge, and recommendation
        """
        if self.asian_handicap_model is None:
            return None

        # Fuzzy match teams
        if self.schedule is not None:
            unique_teams = pd.concat([self.schedule['home_team'], self.schedule['away_team']]).unique().astype(str)
            matched_home = self._find_best_match(home_team, unique_teams)
            if matched_home: home_team = matched_home
            matched_away = self._find_best_match(away_team, unique_teams)
            if matched_away: away_team = matched_away

        features = self.get_asian_handicap_features(home_team, away_team, date_str, league)
        if features is None:
            return None

        # Predict margin
        predicted_margin = self.asian_handicap_model.predict(features)[0]

        # Calculate edge vs handicap line
        # Handicap line is from home perspective (negative = home favorite)
        # e.g., -1.5 means home must win by 2+
        # Predicted margin > abs(handicap_line) means home covers

        edge = predicted_margin - abs(handicap_line) if handicap_line < 0 else \
               predicted_margin + handicap_line  # For positive handicap (underdog)

        # Recommendation logic
        # If line is -1.5 (home favorite), and we predict +2.0, edge = +0.5 -> Bet Home
        # If line is +1.5 (away/underdog), and we predict +0.5, edge = +2.0 -> Bet Home

        threshold = 0.25  # Minimum edge to recommend bet

        if handicap_line < 0:  # Home favorite
            if predicted_margin > (abs(handicap_line) + threshold):
                recommendation = "HOME (Cover)"
                confidence = min((predicted_margin - abs(handicap_line)) / 2, 1.0)
            elif predicted_margin < (abs(handicap_line) - threshold):
                recommendation = "AWAY (+Spread)"
                confidence = min((abs(handicap_line) - predicted_margin) / 2, 1.0)
            else:
                recommendation = "NO BET"
                confidence = 0.0
        else:  # Away favorite or level
            adjusted_margin = predicted_margin + handicap_line
            if adjusted_margin > threshold:
                recommendation = "HOME (Cover)"
                confidence = min(adjusted_margin / 2, 1.0)
            elif adjusted_margin < -threshold:
                recommendation = "AWAY (+Spread)"
                confidence = min(-adjusted_margin / 2, 1.0)
            else:
                recommendation = "NO BET"
                confidence = 0.0

        return {
            'predicted_margin': float(predicted_margin),
            'handicap_line': float(handicap_line),
            'edge': float(edge),
            'recommendation': recommendation,
            'confidence': float(confidence)
        }

class MatchOutcomePredictor:
    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = os.path.join(base_dir, "models", "match_outcome_model.pkl")
        self.encoder_path = os.path.join(base_dir, "models", "team_label_encoder.pkl")
        self.data_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")

        self.model = None
        self.team_encoder = None
        self.df = None

        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path) and os.path.exists(self.encoder_path):
            self.model = joblib.load(self.model_path)
            self.team_encoder = joblib.load(self.encoder_path)
        else:
            print("Match outcome model or encoder not found.")

        if os.path.exists(self.data_path):
            self.df = pd.read_csv(self.data_path)
            self.df['date'] = pd.to_datetime(self.df['date'])

    def get_recent_stats(self, team, date, is_home):
        """Calculates rolling stats for a team up to a given date."""
        if self.df is None:
            return None

        # Filter for team and matches BEFORE the date
        team_matches = self.df[
            ((self.df['home_team'] == team) | (self.df['away_team'] == team)) &
            (self.df['date'] < date)
        ].sort_values('date')

        last_match = team_matches.iloc[-1] if not team_matches.empty else None

        if last_match is None:
            return {
                'Avg_Sh_L5': 10.0, 'Avg_SoT_L5': 4.0, 'Avg_GF_L5': 1.5, 'Avg_GA_L5': 1.5,
                'Avg_xG_L5': 1.3, 'Avg_Poss_L5': 50.0, 'Streak': 0,
                'Avg_Sh_Venue_L5': 10.0, 'Avg_SoT_Venue_L5': 4.0, 'Avg_GF_Venue_L5': 1.5, 'Avg_GA_Venue_L5': 1.5,
                'Avg_xG_Venue_L5': 1.3, 'Avg_Poss_Venue_L5': 50.0, 'Streak_Venue': 0
            }

        # We need to extract the "Avg" features.
        # In the dataset, they are prefixed with Home_ or Away_ depending on where the team played.
        stats = {}
        is_home_last = last_match['home_team'] == team
        prefix = 'Home_' if is_home_last else 'Away_'

        for metric in ['Sh', 'SoT', 'GF', 'GA', 'xG', 'Poss']:
            # Overall L5
            col = f'{prefix}Avg_{metric}_L5'
            stats[f'Avg_{metric}_L5'] = last_match.get(col, 0.0)

            # Venue-specific L5
            # If we want the venue stats *entering* the next match, we need to look at the last match's venue stats.
            # BUT, the venue stats in the dataset are specific to THAT match's venue.
            # If the last match was Home, 'Home_Avg_..._Venue_L5' represents the Home Form entering that match.
            # If the last match was Away, 'Away_Avg_..._Venue_L5' represents the Away Form entering that match.

            # We need the stats relevant for the UPCOMING match.
            # If prediction is for Home, we need Home Form.
            # If prediction is for Away, we need Away Form.

            # This is tricky because 'last_match' might be Home, but we are predicting for Away.
            # So we can't just take the last match's venue stats if the venue is different.
            pass

        # To get the most recent VENUE-SPECIFIC stats, we need to find the last match played AT THAT VENUE.
        venue_matches = team_matches[team_matches['home_team' if is_home else 'away_team'] == team]
        last_venue_match = venue_matches.iloc[-1] if not venue_matches.empty else None

        # Determine prefix for the last venue match
        # If is_home=True, we look for last Home match. Its stats are 'Home_Avg_..._Venue_L5'.
        # If is_home=False, we look for last Away match. Its stats are 'Away_Avg_..._Venue_L5'.

        venue_prefix = 'Home_' if is_home else 'Away_'

        for metric in ['Sh', 'SoT', 'GF', 'GA', 'xG', 'Poss']:
            if last_venue_match is not None:
                col = f'{venue_prefix}Avg_{metric}_Venue_L5'
                # We also need to update this stat with the result of last_venue_match?
                # No, the rolling average in the dataset is "entering" the match.
                # So for the NEXT match, we ideally want the rolling average including the last match.
                # But our dataset features are "entering" stats.
                # Simplification: Use the stats from the last match at that venue.
                # Ideally we should re-calculate, but fetching is easier.
                # Actually, if we use the "entering" stats of the last match, we are missing the data FROM the last match.
                # This is a lag.
                # However, re-calculating rolling averages on the fly is complex without full history.
                # Let's stick to fetching "entering" stats of the last venue match for now,
                # OR better: use the "entering" stats of the last venue match AND update it?
                # That's complicated.
                # Let's just use the values from the last venue match. It's a slight lag (1 game) but consistent with "recent form".
                stats[f'Avg_{metric}_Venue_L5'] = last_venue_match.get(col, 0.0)
            else:
                stats[f'Avg_{metric}_Venue_L5'] = 0.0

        # Calculate Streak (Overall)
        streak_col = f'{prefix}Streak'
        entering_streak = last_match.get(streak_col, 0)
        target = last_match['Target']

        if target == 1: current_streak = 0
        elif (is_home_last and target == 2) or (not is_home_last and target == 0):
            current_streak = entering_streak + 1 if entering_streak > 0 else 1
        else:
            current_streak = entering_streak - 1 if entering_streak < 0 else -1
        stats['Streak'] = current_streak

        # Calculate Streak (Venue)
        if last_venue_match is not None:
            venue_streak_col = f'{venue_prefix}Streak_Venue'
            entering_venue_streak = last_venue_match.get(venue_streak_col, 0)
            venue_target = last_venue_match['Target']
            is_home_venue = is_home # By definition

            if venue_target == 1: current_venue_streak = 0
            elif (is_home_venue and venue_target == 2) or (not is_home_venue and venue_target == 0):
                current_venue_streak = entering_venue_streak + 1 if entering_venue_streak > 0 else 1
            else:
                current_venue_streak = entering_venue_streak - 1 if entering_venue_streak < 0 else -1
            stats['Streak_Venue'] = current_venue_streak
        else:
            stats['Streak_Venue'] = 0

        return stats

    def get_h2h_stats(self, home_team, away_team):
        # Similar simplification: look up last H2H features
        if self.df is None:
            return {'H2H_Home_Wins_L5': 0, 'H2H_Away_Wins_L5': 0, 'H2H_Draws_L5': 0}

        # Find last match between these two
        mask = (
            ((self.df['home_team'] == home_team) & (self.df['away_team'] == away_team)) |
            ((self.df['home_team'] == away_team) & (self.df['away_team'] == home_team))
        )
        h2h_matches = self.df[mask].sort_values('date')

        if h2h_matches.empty:
             return {'H2H_Home_Wins_L5': 0, 'H2H_Away_Wins_L5': 0, 'H2H_Draws_L5': 0}

        last_match = h2h_matches.iloc[-1]

        if last_match['home_team'] == home_team:
            return {
                'H2H_Home_Wins_L5': last_match.get('H2H_Home_Wins_L5', 0),
                'H2H_Away_Wins_L5': last_match.get('H2H_Away_Wins_L5', 0),
                'H2H_Draws_L5': last_match.get('H2H_Draws_L5', 0)
            }
        else:
            # Swapped
            return {
                'H2H_Home_Wins_L5': last_match.get('H2H_Away_Wins_L5', 0),
                'H2H_Away_Wins_L5': last_match.get('H2H_Home_Wins_L5', 0),
                'H2H_Draws_L5': last_match.get('H2H_Draws_L5', 0)
            }

    def predict_match(self, home_team, away_team, date_str=None):
        if self.model is None:
            return {"error": "Model not loaded"}

        if date_str is None:
            date = pd.Timestamp.now()
        else:
            date = pd.to_datetime(date_str)

        # Get Stats
        home_stats = self.get_recent_stats(home_team, date, is_home=True)
        away_stats = self.get_recent_stats(away_team, date, is_home=False)
        h2h_stats = self.get_h2h_stats(home_team, away_team)

        # Prepare Input Vector
        input_data = {
            'Home_Avg_Sh_L5': home_stats['Avg_Sh_L5'],
            'Home_Avg_SoT_L5': home_stats['Avg_SoT_L5'],
            'Home_Avg_GF_L5': home_stats['Avg_GF_L5'],
            'Home_Avg_GA_L5': home_stats['Avg_GA_L5'],
            'Home_Avg_xG_L5': home_stats['Avg_xG_L5'],
            'Home_Avg_Poss_L5': home_stats['Avg_Poss_L5'],

            'Away_Avg_Sh_L5': away_stats['Avg_Sh_L5'],
            'Away_Avg_SoT_L5': away_stats['Avg_SoT_L5'],
            'Away_Avg_GF_L5': away_stats['Avg_GF_L5'],
            'Away_Avg_GA_L5': away_stats['Avg_GA_L5'],
            'Away_Avg_xG_L5': away_stats['Avg_xG_L5'],
            'Away_Avg_Poss_L5': away_stats['Avg_Poss_L5'],

            'H2H_Home_Wins_L5': h2h_stats['H2H_Home_Wins_L5'],
            'H2H_Away_Wins_L5': h2h_stats['H2H_Away_Wins_L5'],
            'H2H_Draws_L5': h2h_stats['H2H_Draws_L5'],

            'Home_Streak': home_stats['Streak'],
            'Away_Streak': away_stats['Streak'],

            'Home_Avg_Sh_Venue_L5': home_stats['Avg_Sh_Venue_L5'],
            'Home_Avg_SoT_Venue_L5': home_stats['Avg_SoT_Venue_L5'],
            'Home_Avg_GF_Venue_L5': home_stats['Avg_GF_Venue_L5'],
            'Home_Avg_GA_Venue_L5': home_stats['Avg_GA_Venue_L5'],
            'Home_Avg_xG_Venue_L5': home_stats['Avg_xG_Venue_L5'],
            'Home_Avg_Poss_Venue_L5': home_stats['Avg_Poss_Venue_L5'],
            'Home_Streak_Venue': home_stats['Streak_Venue'],

            'Away_Avg_Sh_Venue_L5': away_stats['Avg_Sh_Venue_L5'],
            'Away_Avg_SoT_Venue_L5': away_stats['Avg_SoT_Venue_L5'],
            'Away_Avg_GF_Venue_L5': away_stats['Avg_GF_Venue_L5'],
            'Away_Avg_GA_Venue_L5': away_stats['Avg_GA_Venue_L5'],
            'Away_Avg_xG_Venue_L5': away_stats['Avg_xG_Venue_L5'],
            'Away_Avg_Poss_Venue_L5': away_stats['Avg_Poss_Venue_L5'],
            'Away_Streak_Venue': away_stats['Streak_Venue']
        }

        # Encode Teams
        try:
            input_data['HomeTeam_Code'] = self.team_encoder.transform([home_team])[0]
        except:
            input_data['HomeTeam_Code'] = -1 # Unknown

        try:
            input_data['AwayTeam_Code'] = self.team_encoder.transform([away_team])[0]
        except:
            input_data['AwayTeam_Code'] = -1

        feature_order = [
            'Home_Avg_Sh_L5', 'Home_Avg_Sh_Venue_L5',
            'Home_Avg_SoT_L5', 'Home_Avg_SoT_Venue_L5',
            'Home_Avg_GF_L5', 'Home_Avg_GF_Venue_L5',
            'Home_Avg_GA_L5', 'Home_Avg_GA_Venue_L5',
            'Home_Avg_xG_L5', 'Home_Avg_xG_Venue_L5',
            'Home_Avg_Poss_L5', 'Home_Avg_Poss_Venue_L5',

            'Away_Avg_Sh_L5', 'Away_Avg_Sh_Venue_L5',
            'Away_Avg_SoT_L5', 'Away_Avg_SoT_Venue_L5',
            'Away_Avg_GF_L5', 'Away_Avg_GF_Venue_L5',
            'Away_Avg_GA_L5', 'Away_Avg_GA_Venue_L5',
            'Away_Avg_xG_L5', 'Away_Avg_xG_Venue_L5',
            'Away_Avg_Poss_L5', 'Away_Avg_Poss_Venue_L5',

            'H2H_Home_Wins_L5', 'H2H_Away_Wins_L5', 'H2H_Draws_L5',
            'Home_Streak', 'Away_Streak', 'Home_Streak_Venue', 'Away_Streak_Venue',
            'HomeTeam_Code', 'AwayTeam_Code'
        ]

        X = pd.DataFrame([input_data])[feature_order]

        # Predict
        probs = self.model.predict_proba(X)[0]

        return {
            "home_win": float(probs[2]),
            "draw": float(probs[1]),
            "away_win": float(probs[0])
        }

if __name__ == "__main__":
    # Test
    predictor = ShotPredictor()

    # Example: Haaland (Man City) vs Arsenal, 2024-10-01
    p = "Joško Gvardiol"
    t = "Manchester City"
    o = "Leeds United"
    d = "2025-11-29"
    is_home = 1
    pred = predictor.predict(p, t, o, d, is_home)
    if pred is not None:
        print(f"Prediction for {p} ({t}) vs {o} on {d}: {pred:.2f} shots")


class NBAPredictor:
    """
    NBA Spread predictor using XGBoost with 10 features.
    Features: Net_Rtg_Diff, EFG_Diff, ATS_Streak_Diff, Rest_Diff, Turnover_Diff,
              OREB_Diff, FT_Rate_Diff, Off_RTG_STD_Combined, B2B_Combined, Pace_Diff
    """
    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.model_path = os.path.join(base_dir, "models", "nba_spread_model.json")
        self.scaler_path = os.path.join(base_dir, "models", "nba_scaler.pkl")
        self.stats_path = os.path.join(base_dir, "data", "processed", "nba", "latest_nba_stats.json")

        self.model = None
        self.scaler = None
        self.stats = {}

        self.load_resources()

    def load_resources(self):
        print(f"Loading NBA spread model from {self.model_path}...")
        try:
            import xgboost as xgb
            self.model = xgb.XGBRegressor()
            self.model.load_model(self.model_path)
        except Exception as e:
            print(f"Error loading NBA model: {e}")
            self.model = None

        print(f"Loading NBA scaler from {self.scaler_path}...")
        try:
            self.scaler = joblib.load(self.scaler_path)
        except Exception as e:
            print(f"Error loading NBA scaler: {e}")
            self.scaler = None

        print(f"Loading NBA stats from {self.stats_path}...")
        try:
            import json
            if os.path.exists(self.stats_path):
                with open(self.stats_path, 'r') as f:
                    self.stats = json.load(f)
            else:
                 print("Warning: latest_nba_stats.json not found.")
                 self.stats = {}
        except Exception as e:
            print(f"Error loading NBA stats: {e}")
            self.stats = {}

    def predict_spread(self, home_team, away_team):
        """
        Predict spread using 10 features from latest_nba_stats.json
        """
        if self.model is None or self.scaler is None:
            return None

        # Get team stats
        h_stats = self.stats.get(home_team)
        a_stats = self.stats.get(away_team)

        if not h_stats or not a_stats:
            print(f"Missing stats for {home_team} or {away_team}")
            return None

        # =========================================================
        # ENGINEER 10 FEATURES (matching train_nba_model.py order)
        # =========================================================

        # 1. Net_Rtg_Diff = Off_Rtg_Diff - Def_Rtg_Diff
        home_net_rtg = h_stats.get('AVG_OFF_RTG', 114) - h_stats.get('AVG_DEF_RTG', 114)
        away_net_rtg = a_stats.get('AVG_OFF_RTG', 114) - a_stats.get('AVG_DEF_RTG', 114)
        net_rtg_diff = home_net_rtg - away_net_rtg

        # 2. EFG_Diff - Effective field goal %
        efg_diff = h_stats.get('AVG_EFG', 0.52) - a_stats.get('AVG_EFG', 0.52)

        # 3. ATS_Streak_Diff - Synthetic ATS (use default if not in stats)
        ats_streak_diff = h_stats.get('ATS_STREAK', 2.5) - a_stats.get('ATS_STREAK', 2.5)

        # 4. Rest_Diff
        from datetime import datetime
        today = datetime.now().date()

        def get_rest(last_date_str):
            if not last_date_str: return 3
            try:
                last_date = datetime.strptime(last_date_str, '%Y-%m-%d').date()
                return min((today - last_date).days, 7)
            except:
                return 3

        h_rest = get_rest(h_stats.get('LAST_GAME_DATE'))
        a_rest = get_rest(a_stats.get('LAST_GAME_DATE'))
        rest_diff = h_rest - a_rest

        # 5. Turnover_Diff
        turnover_diff = h_stats.get('AVG_TOV', 14) - a_stats.get('AVG_TOV', 14)

        # 6. OREB_Diff
        oreb_diff = h_stats.get('AVG_OREB', 10) - a_stats.get('AVG_OREB', 10)

        # 7. FT_Rate_Diff (FTA/FGA ratio difference)
        h_ft_rate = h_stats.get('AVG_FTA', 20) / max(h_stats.get('AVG_FGA', 85), 1)
        a_ft_rate = a_stats.get('AVG_FTA', 20) / max(a_stats.get('AVG_FGA', 85), 1)
        ft_rate_diff = h_ft_rate - a_ft_rate

        # 8. Off_RTG_STD_Combined (volatility)
        off_rtg_std_combined = h_stats.get('OFF_RTG_STD', 8) + a_stats.get('OFF_RTG_STD', 8)

        # 9. B2B_Combined (back-to-back flags)
        h_is_b2b = 1 if h_rest <= 1 else 0
        a_is_b2b = 1 if a_rest <= 1 else 0
        b2b_combined = h_is_b2b + a_is_b2b

        # 10. Pace_Diff
        pace_diff = h_stats.get('AVG_PACE', 99) - a_stats.get('AVG_PACE', 99)

        # Create feature vector (ORDER MUST MATCH TRAINING)
        features = [[
            net_rtg_diff,        # 1
            efg_diff,            # 2
            ats_streak_diff,     # 3
            rest_diff,           # 4
            turnover_diff,       # 5
            oreb_diff,           # 6
            ft_rate_diff,        # 7
            off_rtg_std_combined,# 8
            b2b_combined,        # 9
            pace_diff            # 10
        ]]

        # Scale and predict
        features_scaled = self.scaler.transform(features)
        predicted_margin = float(self.model.predict(features_scaled)[0])

        return predicted_margin


class NBATotalsPredictor:
    """
    NBA Totals predictor using Ridge regression only (best performing model).
    Features: Combined_PTS, Pace_Proj, Combined_Def_RTG, Combined_TOV,
              Combined_FT_Rate, Combined_Rest_Days, Pace_STD_Combined, Pace_Clash
    """
    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.ridge_path = os.path.join(base_dir, "models", "nba_totals_ridge.pkl")
        self.scaler_path = os.path.join(base_dir, "models", "nba_totals_scaler.pkl")
        self.stats_path = os.path.join(base_dir, "data", "processed", "nba", "latest_nba_stats.json")

        self.ridge = None
        self.scaler = None
        self.stats = {}

        self.load_resources()

    def load_resources(self):
        print(f"Loading NBA Totals model (Ridge only)...")
        try:
            self.ridge = joblib.load(self.ridge_path)
            self.scaler = joblib.load(self.scaler_path)

            if os.path.exists(self.stats_path):
                with open(self.stats_path, 'r') as f:
                    self.stats = json.load(f)
        except Exception as e:
            print(f"Error loading NBA Totals resources: {e}")

    def predict_total(self, home_team, away_team, vegas_line=None):
        if not self.ridge or not self.scaler:
            return None

        # Get stats
        h_stats = self.stats.get(home_team)
        a_stats = self.stats.get(away_team)

        if not h_stats or not a_stats:
            print(f"Missing stats for {home_team} or {away_team}")
            return None

        # =========================================================
        # ENGINEER 8 FEATURES (matching train_nba_totals_model.py)
        # =========================================================

        # 1. Combined_PTS - Recent scoring form
        h_recent_pts = h_stats.get('AVG_OFF_RTG', 114) * h_stats.get('AVG_PACE', 99) / 100
        a_recent_pts = a_stats.get('AVG_OFF_RTG', 114) * a_stats.get('AVG_PACE', 99) / 100
        combined_pts = h_recent_pts + a_recent_pts

        # 2. Pace_Proj - Game speed
        pace_proj = (h_stats.get('AVG_PACE', 99) + a_stats.get('AVG_PACE', 99)) / 2

        # 3. Combined_Def_RTG - Defense strength
        combined_def_rtg = h_stats.get('AVG_DEF_RTG', 114) + a_stats.get('AVG_DEF_RTG', 114)

        # 4. Combined_TOV - Turnovers/chaos
        combined_tov = h_stats.get('AVG_TOV', 14) + a_stats.get('AVG_TOV', 14)

        # 5. Combined_FT_Rate (FTA/FGA)
        h_ft_rate = h_stats.get('AVG_FTA', 20) / max(h_stats.get('AVG_FGA', 85), 1)
        a_ft_rate = a_stats.get('AVG_FTA', 20) / max(a_stats.get('AVG_FGA', 85), 1)
        combined_ft_rate = (h_stats.get('AVG_FTA', 20) + a_stats.get('AVG_FTA', 20)) / max(
            (h_stats.get('AVG_FGA', 85) + a_stats.get('AVG_FGA', 85)), 1
        )

        # 6. Combined_Rest_Days
        from datetime import datetime
        today = datetime.now().date()

        def get_rest(last_date_str):
            if not last_date_str: return 3  # Default to moderate rest
            try:
                last_date = datetime.strptime(last_date_str, '%Y-%m-%d').date()
                return min((today - last_date).days, 7)
            except:
                return 3

        h_rest = get_rest(h_stats.get('LAST_GAME_DATE'))
        a_rest = get_rest(a_stats.get('LAST_GAME_DATE'))
        combined_rest_days = h_rest + a_rest

        # 7. Pace_STD_Combined - Pace volatility (use default if not available)
        pace_std_combined = h_stats.get('PACE_STD', 4) + a_stats.get('PACE_STD', 4)

        # 8. Pace_Clash - Tempo mismatch
        pace_clash = abs(h_stats.get('AVG_PACE', 99) - a_stats.get('AVG_PACE', 99))

        # Create input (order matches training)
        features = [[
            combined_pts,
            pace_proj,
            combined_def_rtg,
            combined_tov,
            combined_ft_rate,
            combined_rest_days,
            pace_std_combined,
            pace_clash
        ]]
        features_scaled = self.scaler.transform(features)

        # Predict with Ridge only
        proj_total = self.ridge.predict(features_scaled)[0]

        # Calculate fatigue for display
        def calc_fatigue(rest):
            if rest <= 1: return 2
            if rest == 2: return 1
            return 0
        fatigue_index = calc_fatigue(h_rest) + calc_fatigue(a_rest)

        result = {
            "projected_total": float(proj_total),
            "details": {
                "pace_proj": pace_proj,
                "eff_proj": combined_pts,  # Using combined_pts as proxy for efficiency
                "fatigue": fatigue_index,
                "recent_combined": combined_pts
            }
        }

        if vegas_line:
            diff = proj_total - vegas_line
            result["vegas_line"] = vegas_line
            result["diff"] = diff
            if diff > 3.0:
                result["recommendation"] = "BET OVER"
            elif diff < -3.0:
                result["recommendation"] = "BET UNDER"
            else:
                result["recommendation"] = "NO BET"

        return result

