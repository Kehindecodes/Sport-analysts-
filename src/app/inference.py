import pandas as pd
import joblib
import numpy as np
from datetime import datetime
import os
import difflib
from scipy.stats import poisson
import json
import threading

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
        self.base_dir = base_dir

        # Model Paths
        self.shot_model_path = model_path if model_path else os.path.join(base_dir, "models", "shot_prediction_model.pkl")
        self.shot_data_path = data_path if data_path else os.path.join(base_dir, "data", "processed", "training_data.csv")

        self.pass_model_path = pass_model_path if pass_model_path else os.path.join(base_dir, "models", "pass_prediction_model.pkl")
        self.pass_data_path = pass_data_path if pass_data_path else os.path.join(base_dir, "data", "processed", "training_data_passes.csv")

        self.btts_model_path = os.path.join(base_dir, "models", "btts_model.pkl")
        self.schedule_path = os.path.join(base_dir, "data", "processed", "training_data_btts.csv")

        self.goals_model_path = os.path.join(base_dir, "models", "goals_model.pkl")
        self.goals_data_path = os.path.join(base_dir, "data", "processed", "training_data_goals.csv")

        self.asian_handicap_model_path = os.path.join(base_dir, "models", "asian_handicap_model.pkl")
        self.asian_handicap_data_path = os.path.join(base_dir, "data", "processed", "training_data_asian_handicap.csv")

        self.corners_model_path = os.path.join(base_dir, "models", "corners_model.pkl")

        # Initialize attributes to None (Lazy Loading)
        self._shot_model = None
        self._shot_data = None

        self._pass_model = None
        self._pass_data = None

        self._btts_model = None
        self._schedule = None

        self._goals_model = None
        self._goals_data = None

        self._asian_handicap_model = None
        self._asian_handicap_data = None

        self._corners_model = None

        self._elo_ratings = None
        self._load_lock = threading.Lock()

    def _load_shot_resources(self):
        if self._shot_model is not None: return

        with self._load_lock:
            if self._shot_model is not None: return
            print(f"Loading shot model from {self.shot_model_path}...")
            try:
                self._shot_model = joblib.load(self.shot_model_path)
                self._shot_data = pd.read_csv(self.shot_data_path)
                self._shot_data['date'] = pd.to_datetime(self._shot_data['date'])
                print("Shot model and data loaded successfully.")
            except FileNotFoundError as e:
                print(f"Error loading shot resources: {e}")
                self._shot_model = None
                self._shot_data = None

    def _load_pass_resources(self):
        if self._pass_model is not None: return

        with self._load_lock:
            if self._pass_model is not None: return
            print(f"Loading pass model from {self.pass_model_path}...")
            try:
                self._pass_model = joblib.load(self.pass_model_path)
                self._pass_data = pd.read_csv(self.pass_data_path)
                self._pass_data['date'] = pd.to_datetime(self._pass_data['date'])
                print("Pass model and data loaded successfully.")
            except FileNotFoundError as e:
                print(f"Error loading pass resources: {e}")
                self._pass_model = None
                self._pass_data = None

    def _load_btts_resources(self):
        if self._btts_model is not None: return

        with self._load_lock:
            if self._btts_model is None:
                print(f"Loading BTTS model from {self.btts_model_path}...")
                try:
                    self._btts_model = joblib.load(self.btts_model_path)
                    self._schedule = pd.read_csv(self.schedule_path)
                    self._schedule['date'] = pd.to_datetime(self._schedule['date'])
                    self._schedule = self._schedule[self._schedule['home_score'].notna()]
                    print("BTTS model and schedule loaded successfully.")
                except FileNotFoundError as e:
                    print(f"Error loading BTTS resources: {e}")
                    self._btts_model = None
                    self._schedule = None

    def _load_goals_resources(self):
        if self._goals_model is not None: return

        print(f"Loading Goals model from {self.goals_model_path}...")
        try:
            self._goals_model = joblib.load(self.goals_model_path)
            self._goals_data = pd.read_csv(self.goals_data_path)
            self._goals_data['date'] = pd.to_datetime(self._goals_data['date'])
            print("Goals model and data loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error loading Goals resources: {e}")
            self._goals_model = None
            self._goals_data = None

    def _load_asian_handicap_resources(self):
        if self._asian_handicap_model is not None: return

        with self._load_lock:
            if self._asian_handicap_model is None:
                print(f"Loading Asian Handicap model from {self.asian_handicap_model_path}...")
                try:
                    self._asian_handicap_model = joblib.load(self.asian_handicap_model_path)
                    self._asian_handicap_data = pd.read_csv(self.asian_handicap_data_path)
                    self._asian_handicap_data['date'] = pd.to_datetime(self._asian_handicap_data['date'])
                    print("Asian Handicap model loaded successfully.")
                except FileNotFoundError as e:
                    print(f"Error loading Asian Handicap resources: {e}")
                    self._asian_handicap_model = None
                    self._asian_handicap_data = None

    def _load_elo_ratings(self):
        if self._elo_ratings is not None: return

        elo_path = os.path.join(self.base_dir, "data", "processed", "current_elo_ratings.csv")
        self._elo_ratings = {}
        try:
            if os.path.exists(elo_path):
                elo_df = pd.read_csv(elo_path)
                self._elo_ratings = dict(zip(elo_df['Team'], elo_df['Elo']))
                print(f"Loaded {len(self._elo_ratings)} Elo ratings for ShotPredictor.")
        except Exception as e:
            print(f"Error loading Elo ratings: {e}")

    def _load_corners_resources(self):
        if self._corners_model is not None: return

        print(f"Loading corners model from {self.corners_model_path}...")
        try:
           self._corners_model = joblib.load(self.corners_model_path)
           print("Corners model loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error loading Corners model: {e}")
            self._corners_model = None

    # Properties to access models (triggers loading)
    @property
    def shot_model(self):
        self._load_shot_resources()
        return self._shot_model

    @property
    def shot_data(self):
        self._load_shot_resources()
        return self._shot_data

    @property # Use for self.data alias
    def data(self):
        self._load_shot_resources()
        return self._shot_data

    def pre_warm_all(self):
        """Force load all models and data (call before multi-threading)"""
        print("Pre-warming ShotPredictor models...")
        self._load_shot_resources()
        self._load_pass_resources()
        self._load_btts_resources()
        self._load_goals_resources()
        self._load_asian_handicap_resources()
        self._load_elo_ratings()
        self._load_corners_resources()
        print("ShotPredictor pre-warming complete.")

    @property
    def pass_model(self):
        self._load_pass_resources()
        return self._pass_model

    @property
    def pass_data(self):
        self._load_pass_resources()
        return self._pass_data

    @property
    def btts_model(self):
        self._load_btts_resources()
        return self._btts_model

    @property
    def schedule(self):
        self._load_btts_resources()
        return self._schedule

    @property
    def goals_model(self):
        self._load_goals_resources()
        return self._goals_model

    @property
    def goals_data(self):
        self._load_goals_resources()
        return self._goals_data

    @property
    def asian_handicap_model(self):
        self._load_asian_handicap_resources()
        return self._asian_handicap_model

    @property
    def asian_handicap_data(self):
        self._load_asian_handicap_resources()
        return self._asian_handicap_data

    @property
    def elo_ratings(self):
        self._load_elo_ratings()
        return self._elo_ratings

    @property
    def corners_model(self):
        self._load_corners_resources()
        return self._corners_model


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

    def _get_rolling_xg(self, team_name, date, n_matches: int = 5):
        """
        Calculate rolling xG stats from FBRef schedule data.
        Returns: {'xg_avg': float, 'xga_avg': float} or None if insufficient data.
        """
        history = self._get_team_history(team_name, date)
        if history.empty or len(history) < 1:
            return None

        recent = history.head(n_matches)
        # Filter out NaN xg values
        valid_xg = recent.dropna(subset=['xg_for', 'xg_against'])
        if valid_xg.empty:
            return None

        return {
            'xg_avg': float(valid_xg['xg_for'].mean()),
            'xga_avg': float(valid_xg['xg_against'].mean())
        }

    def _get_venue_cs_rate(self, team_name, date, at_home: bool, n_matches: int = 5) -> float:
        """
        Get clean sheet rate for venue-specific matches (home or away).
        Used for Clean Sheet Toggle adjustment.
        """
        history = self._get_team_history(team_name, date)
        if history.empty:
            return 0.0
        venue_matches = history[history['is_home'] == (1 if at_home else 0)].head(n_matches)
        if venue_matches.empty:
            return 0.0
        return float(venue_matches['clean_sheet'].mean())

    def _get_h2h_total_goals(self, home_team, away_team, date, n_matches: int = 5) -> float:
        """
        Get average total goals from H2H history.
        Used for Chaos Multiplier adjustment.
        """
        if self.schedule is None:
            return 0.0
        h2h = self.schedule[
            (((self.schedule['home_team'] == home_team) & (self.schedule['away_team'] == away_team)) |
             ((self.schedule['home_team'] == away_team) & (self.schedule['away_team'] == home_team))) &
            (self.schedule['date'] < date)
        ].copy()
        if h2h.empty:
            return 0.0
        h2h['total_goals'] = h2h['home_score'] + h2h['away_score']
        return float(h2h.head(n_matches)['total_goals'].mean())

    def get_btts_features(self, home_team, away_team, date_str, league=None):
        """
        Generate features for BTTS prediction matching the new Poisson-based model.
        Required features: hybrid_btts_prob, poisson_btts_prob, zero_zero_risk, combined_xga,
        combined_xg, league_btts_avg, combined_sot, home_cs_rate_L5, elo_diff,
        recent_btts_rate, elo_sum, away_goal_conversion, rest_days_combined
        """
        if self.schedule is None:
            return None

        target_date = pd.to_datetime(date_str)

        # Get History
        home_history = self._get_team_history(home_team, target_date)
        away_history = self._get_team_history(away_team, target_date)

        if home_history.empty or away_history.empty:
            print("Not enough history for BTTS prediction.")
            return None

        # === CALCULATE POISSON EXPECTED GOALS ===
        # League averages
        league_avg_home_goals = 1.55
        league_avg_away_goals = 1.20

        # Home team attack (goals scored at home)
        home_home_history = home_history[home_history['is_home'] == 1]
        home_avg_gf = home_home_history['goals_for'].mean() if len(home_home_history) > 0 else league_avg_home_goals

        # Away team defense (goals conceded away)
        away_away_history = away_history[away_history['is_home'] == 0]
        away_avg_ga = away_away_history['goals_against'].mean() if len(away_away_history) > 0 else league_avg_home_goals

        # Away team attack (goals scored away)
        away_avg_gf = away_away_history['goals_for'].mean() if len(away_away_history) > 0 else league_avg_away_goals

        # Home team defense (goals conceded at home)
        home_avg_ga = home_home_history['goals_against'].mean() if len(home_home_history) > 0 else league_avg_away_goals

        # Attack/Defense Strengths
        home_att_str = home_avg_gf / league_avg_home_goals if league_avg_home_goals > 0 else 1.0
        away_def_str = away_avg_ga / league_avg_home_goals if league_avg_home_goals > 0 else 1.0
        away_att_str = away_avg_gf / league_avg_away_goals if league_avg_away_goals > 0 else 1.0
        home_def_str = home_avg_ga / league_avg_away_goals if league_avg_away_goals > 0 else 1.0

        # Expected Goals (Poisson Lambda)
        import numpy as np
        exp_home_goals = max(0.3, min(4.0, league_avg_home_goals * home_att_str * away_def_str))
        exp_away_goals = max(0.3, min(4.0, league_avg_away_goals * away_att_str * home_def_str))

        # Poisson BTTS Probability = P(Home scores) * P(Away scores)
        prob_home_scores = 1 - np.exp(-exp_home_goals)
        prob_away_scores = 1 - np.exp(-exp_away_goals)
        poisson_btts_prob = prob_home_scores * prob_away_scores

        # Zero-Zero Risk = P(0-0)
        zero_zero_risk = np.exp(-exp_home_goals) * np.exp(-exp_away_goals)

        # Hybrid BTTS (pure Poisson since we don't have H2H in real-time)
        hybrid_btts_prob = poisson_btts_prob

        # === OTHER FEATURES ===
        # Combined xG (L5)
        home_xg_l5 = home_history.head(5)['xg_for'].mean() if 'xg_for' in home_history.columns else 1.35
        away_xg_l5 = away_history.head(5)['xg_for'].mean() if 'xg_for' in away_history.columns else 1.20
        combined_xg = home_xg_l5 + away_xg_l5

        # Combined xGA (L5)
        home_xga_l5 = home_history.head(5)['xg_against'].mean() if 'xg_against' in home_history.columns else 1.20
        away_xga_l5 = away_history.head(5)['xg_against'].mean() if 'xg_against' in away_history.columns else 1.35
        combined_xga = home_xga_l5 + away_xga_l5

        # League BTTS average
        league_btts_avgs = {
            'ENG_Premier_League': 0.52,
            'GER_Bundesliga': 0.56,
            'ESP_La_Liga': 0.49,
            'ITA_Serie_A': 0.50,
            'FRA_Ligue_1': 0.48
        }
        league_btts_avg = league_btts_avgs.get(league, 0.50)

        # Combined SOT (placeholder - estimate from xG)
        combined_sot = combined_xg * 3.0  # Roughly 3 SOT per xG

        # Home CS rate L5
        home_cs_count = (home_history.head(5)['goals_against'] == 0).sum() if not home_history.empty else 0
        home_cs_rate_L5 = home_cs_count / 5.0

        # Elo features
        home_elo = self.elo_ratings.get(home_team, 1500) if self.elo_ratings else 1500
        away_elo = self.elo_ratings.get(away_team, 1500) if self.elo_ratings else 1500
        elo_diff = home_elo - away_elo
        elo_sum = home_elo + away_elo

        # Recent BTTS rate (combined)
        home_btts_rate = home_history.head(5)['btts'].mean() if 'btts' in home_history.columns else 0.5
        away_btts_rate = away_history.head(5)['btts'].mean() if 'btts' in away_history.columns else 0.5
        recent_btts_rate = (home_btts_rate + away_btts_rate) / 2

        # Away goal conversion (goals / shots approximation)
        away_goals_l5 = away_history.head(5)['goals_for'].mean() if not away_history.empty else 1.2
        away_goal_conversion = away_goals_l5 / 12.0  # ~12 shots per game avg

        # Rest days (placeholder)
        rest_days_combined = 14  # Default 7 days each

        features = {
            'hybrid_btts_prob': hybrid_btts_prob,
            'poisson_btts_prob': poisson_btts_prob,
            'zero_zero_risk': zero_zero_risk,
            'combined_xga': combined_xga,
            'combined_xg': combined_xg,
            'league_btts_avg': league_btts_avg,
            'combined_sot': combined_sot,
            'home_cs_rate_L5': home_cs_rate_L5,
            'elo_diff': elo_diff,
            'recent_btts_rate': recent_btts_rate,
            'elo_sum': elo_sum,
            'away_goal_conversion': away_goal_conversion,
            'rest_days_combined': rest_days_combined,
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
        """
        Generate features for Goals prediction matching the new Poisson-based model.
        Required features: poisson_total_goals, poisson_over25_prob, combined_xg, combined_xga,
        combined_total_L5, combined_volatility, combined_cs_rate, league_avg_goals, elo_diff, elo_sum
        """
        import math

        # Get history
        home_history = self._get_team_history(home_team, date_str)
        away_history = self._get_team_history(away_team, date_str)

        if home_history.empty or away_history.empty:
            return None

        # === CALCULATE POISSON EXPECTED GOALS ===
        league_avg_home_goals = 1.55
        league_avg_away_goals = 1.20

        # Home team stats
        home_home_history = home_history[home_history['is_home'] == 1]
        home_avg_gf = home_home_history['goals_for'].mean() if len(home_home_history) > 0 else league_avg_home_goals
        home_avg_ga = home_home_history['goals_against'].mean() if len(home_home_history) > 0 else league_avg_away_goals

        # Away team stats
        away_away_history = away_history[away_history['is_home'] == 0]
        away_avg_gf = away_away_history['goals_for'].mean() if len(away_away_history) > 0 else league_avg_away_goals
        away_avg_ga = away_away_history['goals_against'].mean() if len(away_away_history) > 0 else league_avg_home_goals

        # Strengths
        home_att_str = home_avg_gf / league_avg_home_goals if league_avg_home_goals > 0 else 1.0
        away_def_str = away_avg_ga / league_avg_home_goals if league_avg_home_goals > 0 else 1.0
        away_att_str = away_avg_gf / league_avg_away_goals if league_avg_away_goals > 0 else 1.0
        home_def_str = home_avg_ga / league_avg_away_goals if league_avg_away_goals > 0 else 1.0

        # Expected Goals
        exp_home_goals = max(0.3, min(4.0, league_avg_home_goals * home_att_str * away_def_str))
        exp_away_goals = max(0.3, min(4.0, league_avg_away_goals * away_att_str * home_def_str))

        # Poisson Total Goals
        poisson_total_goals = exp_home_goals + exp_away_goals

        # Over 2.5 Probability (using Poisson)
        def prob_over_25(exp_home, exp_away):
            prob_under = 0
            for h in range(3):
                for a in range(3 - h):
                    p_h = np.exp(-exp_home) * (exp_home ** h) / math.factorial(h)
                    p_a = np.exp(-exp_away) * (exp_away ** a) / math.factorial(a)
                    prob_under += p_h * p_a
            return 1 - prob_under

        poisson_over25_prob = prob_over_25(exp_home_goals, exp_away_goals)

        # === OTHER FEATURES ===
        # Combined xG (L5)
        home_xg_l5 = home_history.head(5)['xg_for'].mean() if 'xg_for' in home_history.columns else 1.35
        away_xg_l5 = away_history.head(5)['xg_for'].mean() if 'xg_for' in away_history.columns else 1.20
        combined_xg = home_xg_l5 + away_xg_l5

        # Combined xGA (L5)
        home_xga_l5 = home_history.head(5)['xg_against'].mean() if 'xg_against' in home_history.columns else 1.20
        away_xga_l5 = away_history.head(5)['xg_against'].mean() if 'xg_against' in away_history.columns else 1.35
        combined_xga = home_xga_l5 + away_xga_l5

        # Combined total goals L5
        home_total_l5 = home_history.head(5).apply(lambda x: x['goals_for'] + x['goals_against'], axis=1).mean() if not home_history.empty else 2.7
        away_total_l5 = away_history.head(5).apply(lambda x: x['goals_for'] + x['goals_against'], axis=1).mean() if not away_history.empty else 2.7
        combined_total_L5 = home_total_l5 + away_total_l5

        # Volatility
        home_vol = home_history.head(5)['goals_for'].std() if len(home_history) >= 2 else 0.0
        away_vol = away_history.head(5)['goals_for'].std() if len(away_history) >= 2 else 0.0
        combined_volatility = (home_vol + away_vol) / 2

        # Clean sheet rate
        home_cs_rate = (home_history.head(5)['goals_against'] == 0).mean() if not home_history.empty else 0.25
        away_cs_rate = (away_history.head(5)['goals_against'] == 0).mean() if not away_history.empty else 0.25
        combined_cs_rate = (home_cs_rate + away_cs_rate) / 2

        # League average goals
        league_avg_goals_dict = {
            'ENG_Premier_League': 2.8,
            'GER_Bundesliga': 3.2,
            'ESP_La_Liga': 2.6,
            'ITA_Serie_A': 2.7,
            'FRA_Ligue_1': 2.6
        }
        league_avg_goals = league_avg_goals_dict.get(league, 2.7)

        # Elo features
        home_elo = self.elo_ratings.get(home_team, 1500) if self.elo_ratings else 1500
        away_elo = self.elo_ratings.get(away_team, 1500) if self.elo_ratings else 1500
        elo_diff = home_elo - away_elo
        elo_sum = home_elo + away_elo

        features = {
            'poisson_total_goals': poisson_total_goals,
            'poisson_over25_prob': poisson_over25_prob,
            'combined_xg': combined_xg,
            'combined_xga': combined_xga,
            'combined_total_L5': combined_total_L5,
            'combined_volatility': combined_volatility,
            'combined_cs_rate': combined_cs_rate,
            'league_avg_goals': league_avg_goals,
            'elo_diff': elo_diff,
            'elo_sum': elo_sum,
            'exp_home_goals': exp_home_goals,
            'exp_away_goals': exp_away_goals,
        }

        return pd.DataFrame([features])

    def predict_corners(self, team, opponent, is_home, date, league):
        """
        Predict the number of corners for a team.
        """
        # Load model if not loaded
        if self.corners_model is None:
             raise FileNotFoundError(f"Corners model not found at {self.corners_model_path}")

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

        # New model format: dict with 'model', 'preprocessor', 'features'
        if isinstance(self.goals_model, dict):
            model = self.goals_model['model']
            preprocessor = self.goals_model['preprocessor']
            feature_order = self.goals_model['features']

            # Ensure correct feature order
            for col in feature_order:
                if col not in features.columns:
                    features[col] = 0

            X = features[feature_order]
            X_scaled = preprocessor.transform(X)
            predicted_goals = model.predict(X_scaled)[0]
        else:
            # Legacy model format
            predicted_goals = self.goals_model.predict(features)[0]

        # Poisson Probabilities
        mean = max(0.5, predicted_goals)  # Ensure positive
        prob_over_2_5 = 1 - poisson.cdf(2, mean)
        prob_over_3_5 = 1 - poisson.cdf(3, mean)

        # 80% likely range
        low = max(0, int(poisson.ppf(0.10, mean)))
        high = int(poisson.ppf(0.90, mean))

        # Calculate individual team xG/lambda for scoreline models
        # Use rolling L5 FBRef xG data for consistency with training
        home_xg = None
        away_xg = None
        xg_source = "calculated"

        target_date = pd.to_datetime(date_str)
        h_stats = self._get_rolling_xg(home_team, target_date, n_matches=5)
        a_stats = self._get_rolling_xg(away_team, target_date, n_matches=5)

        if h_stats and a_stats:
            # Blend: (Home Attack + Away Defense) / 2
            # We use the predicted total goals (mean) and split it by the rolling xG ratio
            ext_h_xg = (h_stats['xg_avg'] + a_stats['xga_avg']) / 2
            ext_a_xg = (a_stats['xg_avg'] + h_stats['xga_avg']) / 2

            ext_total = ext_h_xg + ext_a_xg
            if ext_total > 0:
                home_xg = mean * (ext_h_xg / ext_total)
                away_xg = mean * (ext_a_xg / ext_total)
                xg_source = "rolling_L5 (fbref)"

        # Fallback: We'll use the ratio from the internal features to split the predicted total
        if home_xg is None or away_xg is None:
            exp_home = features['exp_home_goals'].iloc[0]
            exp_away = features['exp_away_goals'].iloc[0]

            total_xg = exp_home + exp_away
            home_ratio = exp_home / total_xg if total_xg > 0 else 0.5
            away_ratio = exp_away / total_xg if total_xg > 0 else 0.5

            home_xg = mean * home_ratio
            away_xg = mean * away_ratio

        # === CLEAN SHEET TOGGLE ===
        # Adjust xG based on venue-specific defensive form
        home_cs_rate = self._get_venue_cs_rate(home_team, target_date, at_home=True)
        away_cs_rate = self._get_venue_cs_rate(away_team, target_date, at_home=False)

        # High CS rate at home → reduce away_xg (up to 25% reduction)
        if home_cs_rate > 0.5:
            away_xg *= (1.0 - (home_cs_rate - 0.5) * 0.5)
        # High CS rate away → reduce home_xg (up to 24% reduction)
        if away_cs_rate > 0.4:
            home_xg *= (1.0 - (away_cs_rate - 0.4) * 0.4)

        # === CHAOS MULTIPLIER ===
        # Boost xG for historically high-scoring matchups
        h2h_avg = self._get_h2h_total_goals(home_team, away_team, target_date)
        if h2h_avg > 3.5:
            chaos_boost = 1.0 + (h2h_avg - 3.5) * 0.08  # 8% per goal above 3.5
            home_xg *= chaos_boost
            away_xg *= chaos_boost

        # === DYNAMIC RHO ===
        # Adjust correlation parameter based on expected scoring level
        combined_xg = home_xg + away_xg
        if combined_xg > 3.5:
            dynamic_rho = -0.02  # High-scoring → weaker draw correlation
        elif combined_xg < 2.0:
            dynamic_rho = -0.10  # Low-scoring → stronger draw correlation
        else:
            dynamic_rho = -0.05  # Default

        return {
            'predicted_goals': float(mean),
            'home_xg': float(home_xg),
            'away_xg': float(away_xg),
            'prob_over_2_5': float(prob_over_2_5),
            'prob_over_3_5': float(prob_over_3_5),
            'lower_bound': int(low),
            'upper_bound': int(high),
            'xg_source': xg_source,
            'dynamic_rho': float(dynamic_rho),
            'home_cs_rate_L5': float(home_cs_rate),
            'away_cs_rate_L5': float(away_cs_rate),
            'h2h_total_avg': float(h2h_avg)
        }

    def get_asian_handicap_features(self, home_team, away_team, date_str, league=None):
        """
        Calculate features for Asian Handicap prediction matching new Poisson-based model.
        Required features: poisson_margin, elo_expected_margin, xg_diff_combined, gd_combined,
        form_diff, attack_diff, defense_diff, combined_volatility, league_avg_margin
        """
        if self.schedule is None:
            return None

        target_date = pd.to_datetime(date_str)

        # Get History
        home_history = self._get_team_history(home_team, target_date)
        away_history = self._get_team_history(away_team, target_date)

        if home_history.empty or away_history.empty:
            print("Not enough history for Asian Handicap prediction.")
            return None

        # === CALCULATE POISSON EXPECTED MARGIN ===
        league_avg_home_goals = 1.55
        league_avg_away_goals = 1.20

        # Home team stats
        home_home_history = home_history[home_history['is_home'] == 1]
        home_avg_gf = home_home_history['goals_for'].mean() if len(home_home_history) > 0 else league_avg_home_goals
        home_avg_ga = home_home_history['goals_against'].mean() if len(home_home_history) > 0 else league_avg_away_goals

        # Away team stats
        away_away_history = away_history[away_history['is_home'] == 0]
        away_avg_gf = away_away_history['goals_for'].mean() if len(away_away_history) > 0 else league_avg_away_goals
        away_avg_ga = away_away_history['goals_against'].mean() if len(away_away_history) > 0 else league_avg_home_goals

        # Strengths
        home_att_str = home_avg_gf / league_avg_home_goals if league_avg_home_goals > 0 else 1.0
        away_def_str = away_avg_ga / league_avg_home_goals if league_avg_home_goals > 0 else 1.0
        away_att_str = away_avg_gf / league_avg_away_goals if league_avg_away_goals > 0 else 1.0
        home_def_str = home_avg_ga / league_avg_away_goals if league_avg_away_goals > 0 else 1.0

        # Expected Goals
        exp_home_goals = max(0.3, min(4.0, league_avg_home_goals * home_att_str * away_def_str))
        exp_away_goals = max(0.3, min(4.0, league_avg_away_goals * away_att_str * home_def_str))

        # Poisson Expected Margin
        poisson_margin = exp_home_goals - exp_away_goals

        # === ELO FEATURES ===
        home_elo = self.elo_ratings.get(home_team, 1500) if self.elo_ratings else 1500
        away_elo = self.elo_ratings.get(away_team, 1500) if self.elo_ratings else 1500
        elo_diff = home_elo - away_elo
        elo_expected_margin = elo_diff / 400 * 1.5  # Convert to margin

        # === OTHER FEATURES ===
        def get_avg(df, col, window):
            return df[col].head(window).mean() if not df.empty else 0

        # xG difference
        home_xg_l5 = home_history.head(5)['xg_for'].mean() if 'xg_for' in home_history.columns else 1.35
        home_xga_l5 = home_history.head(5)['xg_against'].mean() if 'xg_against' in home_history.columns else 1.20
        away_xg_l5 = away_history.head(5)['xg_for'].mean() if 'xg_for' in away_history.columns else 1.20
        away_xga_l5 = away_history.head(5)['xg_against'].mean() if 'xg_against' in away_history.columns else 1.35

        home_xg_diff = home_xg_l5 - home_xga_l5
        away_xg_diff = away_xg_l5 - away_xga_l5
        xg_diff_combined = home_xg_diff - away_xg_diff

        # Goal difference
        home_history_copy = home_history.copy()
        away_history_copy = away_history.copy()
        home_history_copy['goal_diff'] = home_history_copy['goals_for'] - home_history_copy['goals_against']
        away_history_copy['goal_diff'] = away_history_copy['goals_for'] - away_history_copy['goals_against']

        home_gd_l5 = home_history_copy.head(5)['goal_diff'].mean() if not home_history_copy.empty else 0
        away_gd_l5 = away_history_copy.head(5)['goal_diff'].mean() if not away_history_copy.empty else 0
        gd_combined = home_gd_l5 - away_gd_l5

        # Form
        home_form = home_history_copy.head(3)['goal_diff'].clip(-1, 1).sum() if len(home_history_copy) >= 3 else 0
        away_form = away_history_copy.head(3)['goal_diff'].clip(-1, 1).sum() if len(away_history_copy) >= 3 else 0
        form_diff = home_form - away_form

        # Attack/Defense diff
        home_gf_l5 = get_avg(home_history, 'goals_for', 5)
        home_ga_l5 = get_avg(home_history, 'goals_against', 5)
        away_gf_l5 = get_avg(away_history, 'goals_for', 5)
        away_ga_l5 = get_avg(away_history, 'goals_against', 5)

        attack_diff = home_gf_l5 - away_gf_l5
        defense_diff = away_ga_l5 - home_ga_l5  # Inverted

        # Volatility
        home_vol = home_history_copy.head(5)['goal_diff'].std() if len(home_history_copy) >= 2 else 0.0
        away_vol = away_history_copy.head(5)['goal_diff'].std() if len(away_history_copy) >= 2 else 0.0
        combined_volatility = (home_vol + away_vol) / 2

        # League average margin
        league_avg_margin_dict = {
            'ENG_Premier_League': 0.35,
            'GER_Bundesliga': 0.40,
            'ESP_La_Liga': 0.25,
            'ITA_Serie_A': 0.30,
            'FRA_Ligue_1': 0.25
        }
        league_avg_margin = league_avg_margin_dict.get(league, 0.30)

        features = {
            'poisson_margin': poisson_margin,
            'elo_expected_margin': elo_expected_margin,
            'xg_diff_combined': xg_diff_combined,
            'gd_combined': gd_combined,
            'form_diff': form_diff,
            'attack_diff': attack_diff,
            'defense_diff': defense_diff,
            'combined_volatility': combined_volatility,
            'league_avg_margin': league_avg_margin,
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

        # New model format: dict with 'model', 'preprocessor', 'features'
        if isinstance(self.asian_handicap_model, dict):
            model = self.asian_handicap_model['model']
            preprocessor = self.asian_handicap_model['preprocessor']
            feature_order = self.asian_handicap_model['features']

            # Ensure correct feature order
            for col in feature_order:
                if col not in features.columns:
                    features[col] = 0

            X = features[feature_order]
            X_scaled = preprocessor.transform(X)
            predicted_margin = model.predict(X_scaled)[0]
        else:
            # Legacy model format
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
        self.data_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")
        self.elo_path = os.path.join(base_dir, "data", "processed", "current_elo_ratings.csv")
        # Odds cache is in project root/data/cache, not src/data/cache
        project_root = os.path.dirname(base_dir)
        self.odds_cache_path = os.path.join(project_root, "data", "cache", "football_odds_cache.json")


        self.model = None
        self.df = None
        self.elo_ratings = {}
        self.odds_cache = {}  # Team -> odds dict

        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
            print("Match outcome model loaded.")
        else:
            print(f"Match outcome model not found at {self.model_path}")

        # Load odds cache
        if os.path.exists(self.odds_cache_path):
            try:
                with open(self.odds_cache_path, 'r') as f:
                    cache_raw = json.load(f)
                # Flatten all leagues into single dict
                for league_key, league_data in cache_raw.items():
                    if 'data' in league_data:
                        for team, odds in league_data['data'].items():
                            self.odds_cache[team] = odds
                print(f"Loaded odds for {len(self.odds_cache)} teams from cache.")
            except Exception as e:
                print(f"Error loading odds cache: {e}")

        if os.path.exists(self.data_path):
            self.df = pd.read_csv(self.data_path)
            self.df['date'] = pd.to_datetime(self.df['date'])

        # Load Elo Ratings
        if os.path.exists(self.elo_path):
            try:
                elo_df = pd.read_csv(self.elo_path)
                # Create dict: Team -> Elo
                self.elo_ratings = dict(zip(elo_df['Team'], elo_df['Elo']))
                print(f"Loaded {len(self.elo_ratings)} Elo ratings.")
            except Exception as e:
                print(f"Error loading Elo ratings: {e}")

    def get_recent_stats(self, team, date, is_home):
        """Calculates rolling stats and Form/Rest for a team."""
        if self.df is None:
            return None

        # Filter for team matches BEFORE the target date
        team_matches = self.df[
            ((self.df['home_team'] == team) | (self.df['away_team'] == team)) &
            (self.df['date'] < date) &
            (self.df['date'] >= date - pd.Timedelta(days=365)) # Look back 1 year max for relevance
        ].sort_values('date')

        last_match = team_matches.iloc[-1] if not team_matches.empty else None

        # Defaults
        stats = {
            'Avg_Sh_L5': 10.0, 'Avg_SoT_L5': 3.5, 'Avg_GF_L5': 1.2, 'Avg_GA_L5': 1.2,
            'Avg_xG_L5': 1.2, 'Avg_xGA_L5': 1.2, 'Avg_Poss_L5': 50.0,
            'Streak': 0, 'Rest_Days': 7,
            'Points_L5_Sum': 5, # Default 1 PPG
            'Wins_L5': 1, 'Draws_L5': 2, 'Losses_L5': 2
        }

        if last_match is None:
            return stats

        # Calculate Rest Days
        last_date = pd.to_datetime(last_match['date'])
        rest_days = (date - last_date).days
        stats['Rest_Days'] = min(rest_days, 21) # Cap at 21

        # Calculate Form (Points L5) from actual results in dataframe
        # We need the last 5 matches actually played
        last_5 = team_matches.tail(5)
        wins = 0
        draws = 0
        points = 0

        for _, row in last_5.iterrows():
            target = row['Target']
            # Target: 0=HomeWin, 1=Draw, 2=AwayWin
            if row['home_team'] == team:
                if target == 0: wins += 1; points += 3
                elif target == 1: draws += 1; points += 1
            else: # Away team
                if target == 2: wins += 1; points += 3
                elif target == 1: draws += 1; points += 1

        stats['Wins_L5'] = wins
        stats['Draws_L5'] = draws
        stats['Points_L5_Sum'] = points # Sum of points in last 5 games

        # Avg Stats L5
        # The dataset contains pre-calculated 'Home_Avg_...' features which are rolling averages entering that match.
        # We want the stats entering the NEXT match.
        # Ideally we'd recalculate using the data from the last match.
        # Simplification: Use the pre-calculated stats from the last match,
        # effectively using a 1-game lag for the averages, but it's the best we have without raw stats.

        is_last_home = last_match['home_team'] == team
        prefix = 'Home_' if is_last_home else 'Away_'
        opp_prefix = 'Away_' if is_last_home else 'Home_' # For xGA proxy

        # Mapping: Feature Name -> Column in DF
        # xGA proxy: We use Opponent's xG as our xGA? Or do we have Avg_GA directly?
        # The dataset has 'Avg_GA_L5'.

        stats['Avg_Sh_L5'] = last_match.get(f'{prefix}Avg_Sh_L5', 10.0)
        stats['Avg_SoT_L5'] = last_match.get(f'{prefix}Avg_SoT_L5', 3.5)
        stats['Avg_GF_L5'] = last_match.get(f'{prefix}Avg_GF_L5', 1.2)
        stats['Avg_GA_L5'] = last_match.get(f'{prefix}Avg_GA_L5', 1.2)
        stats['Avg_xG_L5'] = last_match.get(f'{prefix}Avg_xG_L5', 1.2)
        stats['Avg_Poss_L5'] = last_match.get(f'{prefix}Avg_Poss_L5', 50.0)

        # xGA (Expected Goals Against) - often not present as direct column, use GA as proxy if missing
        # If 'Avg_xGA_L5' exists, use it. Otherwise use Avg_GA
        if f'{prefix}Avg_xGA_L5' in last_match:
             stats['Avg_xGA_L5'] = last_match[f'{prefix}Avg_xGA_L5']
        else:
             stats['Avg_xGA_L5'] = stats['Avg_GA_L5'] # Fallback

        # Streak
        stats['Streak'] = last_match.get(f'{prefix}Streak', 0)

        return stats

    def get_h2h_stats(self, home_team, away_team):
        if self.df is None:
            return {'H2H_Home_Wins_L5': 0, 'H2H_Away_Wins_L5': 0, 'H2H_Draws_L5': 0}

        mask = (
            ((self.df['home_team'] == home_team) & (self.df['away_team'] == away_team)) |
            ((self.df['home_team'] == away_team) & (self.df['away_team'] == home_team))
        )
        h2h_matches = self.df[mask].sort_values('date')

        if h2h_matches.empty:
             return {'H2H_Home_Wins_L5': 0, 'H2H_Away_Wins_L5': 0, 'H2H_Draws_L5': 0}

        last_match = h2h_matches.iloc[-1]

        # Return columns directly if they exist
        if 'H2H_Home_Wins_L5' in last_match:
             # Check perspective
            if last_match['home_team'] == home_team:
                return {
                    'H2H_Home_Wins_L5': last_match['H2H_Home_Wins_L5'],
                    'H2H_Away_Wins_L5': last_match['H2H_Away_Wins_L5'],
                    'H2H_Draws_L5': last_match['H2H_Draws_L5']
                }
            else:
                return {
                    'H2H_Home_Wins_L5': last_match['H2H_Away_Wins_L5'],
                    'H2H_Away_Wins_L5': last_match['H2H_Home_Wins_L5'],
                    'H2H_Draws_L5': last_match['H2H_Draws_L5']
                }
        return {'H2H_Home_Wins_L5': 0, 'H2H_Away_Wins_L5': 0, 'H2H_Draws_L5': 0}

    def predict_match(self, home_team, away_team, date_str=None):
        if self.model is None:
            return {"error": "Model not loaded", "home_win": 0.33, "draw": 0.33, "away_win": 0.33}

        if date_str is None:
            date = pd.Timestamp.now()
        else:
            date = pd.to_datetime(date_str)

        # 1. Get Base Stats
        h_stats = self.get_recent_stats(home_team, date, is_home=True)
        a_stats = self.get_recent_stats(away_team, date, is_home=False)
        h2h = self.get_h2h_stats(home_team, away_team)

        # 2. Calculate New Features (11-Feature Set)

        # Elo
        h_elo = self.elo_ratings.get(home_team, 1500)
        a_elo = self.elo_ratings.get(away_team, 1500)
        elo_diff = h_elo - a_elo

        # Difference Metrics
        xg_diff = h_stats['Avg_xG_L5'] - a_stats['Avg_xG_L5']
        xga_diff = h_stats['Avg_xGA_L5'] - a_stats['Avg_xGA_L5']
        sot_diff = h_stats['Avg_SoT_L5'] - a_stats['Avg_SoT_L5']

        # Net Goals
        h_net = h_stats['Avg_GF_L5'] - h_stats['Avg_GA_L5']
        a_net = a_stats['Avg_GF_L5'] - a_stats['Avg_GA_L5']
        net_goals_diff = h_net - a_net

        streak_diff = h_stats['Streak'] - a_stats['Streak']

        # Rest Diff
        rest_diff = h_stats['Rest_Days'] - a_stats['Rest_Days']

        # Poss Diff
        poss_diff = h_stats['Avg_Poss_L5'] - a_stats['Avg_Poss_L5']

        # Conversion
        h_conv = h_stats['Avg_GF_L5'] / max(h_stats['Avg_Sh_L5'], 1.0)
        a_conv = a_stats['Avg_GF_L5'] / max(a_stats['Avg_Sh_L5'], 1.0)
        conv_diff = h_conv - a_conv

        # PPG Diff (Form)
        h_ppg = h_stats['Points_L5_Sum'] / 5.0
        a_ppg = a_stats['Points_L5_Sum'] / 5.0
        ppg_diff = h_ppg - a_ppg

        # H2H Ratios
        total_h2h = h2h['H2H_Home_Wins_L5'] + h2h['H2H_Away_Wins_L5'] + h2h['H2H_Draws_L5'] + 0.01
        h2h_dom = h2h['H2H_Home_Wins_L5'] / total_h2h
        h2h_draw = h2h['H2H_Draws_L5'] / total_h2h

        # 3. Get odds from cache (if available)
        # Try home team first, then common variants
        home_odds = self.odds_cache.get(home_team) or self.odds_cache.get(home_team.replace(" FC", "")) or {}

        # Calculate implied probabilities from odds
        if home_odds:
            home_o = home_odds.get('home_win', 2.5)
            draw_o = home_odds.get('draw', 3.5)
            away_o = home_odds.get('away_win', 3.0)
            # Convert to probabilities (removing overround)
            total_implied = (1/home_o) + (1/draw_o) + (1/away_o)
            home_prob = (1/home_o) / total_implied
            draw_prob = (1/draw_o) / total_implied
            away_prob = (1/away_o) / total_implied
            favorite_prob = max(home_prob, draw_prob, away_prob)
            odds_home_edge = home_prob - away_prob
        else:
            # Defaults if no odds available
            home_prob = 0.40
            draw_prob = 0.28
            away_prob = 0.32
            favorite_prob = 0.40
            odds_home_edge = 0.08

        # Construct Feature DataFrame (Order MUST match training - 16 features)
        features = {
            # BETTING ODDS (from cache or defaults)
            'home_prob': home_prob,
            'draw_prob': draw_prob,
            'away_prob': away_prob,
            'favorite_prob': favorite_prob,
            'odds_home_edge': odds_home_edge,

            # QUALITY
            'Elo_Diff': elo_diff,

            # PERFORMANCE
            'xG_Diff': xg_diff,
            'xGA_Diff': xga_diff,
            'SoT_Diff': sot_diff,

            # FORM
            'Points_Per_Game_L5_Diff': ppg_diff,
            'Net_Goals_Diff': net_goals_diff,
            'Streak_Diff': streak_diff,

            # CONTEXT
            'Poss_Diff': poss_diff,
            'Conversion_Diff': conv_diff,

            # HISTORY
            'H2H_Home_Dominance': h2h_dom,
            'H2H_Draw_Rate': h2h_draw
        }


        X = pd.DataFrame([features])

        # 4. Predict
        try:
            probs = self.model.predict_proba(X)[0]
            # XGBoost classes: 0=Home, 1=Draw, 2=Away (Check training script class mapping!)
            # Looking at training: Target is 0=Home, 1=Draw, 2=Away.
            # But XGBoost `classes_` attribute will confirm.
            # Usually sorted: [0, 1, 2] -> [Home, Draw, Away]

            return {
                "home_win": float(probs[0]),
                "draw": float(probs[1]),
                "away_win": float(probs[2])
            }
        except Exception as e:
            print(f"Prediction error: {e}")
            import traceback
            traceback.print_exc()
            return {"home_win": 0.33, "draw": 0.33, "away_win": 0.33}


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
    NBA Spread predictor using XGBoost with 11 features.
    Features: Net_Rtg_Diff, EFG_Diff, ATS_Streak_Diff, Rest_Diff, Turnover_Diff,
              OREB_Diff, FT_Rate_Diff, Off_RTG_STD_Combined, B2B_Combined, Pace_Diff,
              3P_Dep_Diff
    """
    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.model_path = os.path.join(base_dir, "models", "nba_spread_model.json")
        self.scaler_path = os.path.join(base_dir, "models", "nba_scaler.pkl")
        self.stats_path = os.path.join(base_dir, "src", "data", "processed", "nba", "latest_nba_stats.json")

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

        # 11. 3P_Dep_Diff (3-point dependency: FG3A/FGA ratio difference)
        h_3p_dep = h_stats.get('AVG_FG3A', 35) / max(h_stats.get('AVG_FGA', 85), 1)
        a_3p_dep = a_stats.get('AVG_FG3A', 35) / max(a_stats.get('AVG_FGA', 85), 1)
        three_p_dep_diff = h_3p_dep - a_3p_dep

        # Create feature vector (ORDER MUST MATCH TRAINING - 11 features)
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
            pace_diff,           # 10
            three_p_dep_diff     # 11 - NEW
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
        self.stats_path = os.path.join(base_dir, "src", "data", "processed", "nba", "latest_nba_stats.json")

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

