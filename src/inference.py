import pandas as pd
import joblib
import numpy as np
from datetime import datetime
import os
import difflib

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
    def __init__(self, model_path=None, data_path=None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        if model_path is None:
            model_path = os.path.join(base_dir, "models", "shot_prediction_model.pkl")
        if data_path is None:
            data_path = os.path.join(base_dir, "data", "processed", "training_data.csv")

        print(f"Loading model from {model_path}...")
        try:
            self.model = joblib.load(model_path)
            self.data = pd.read_csv(data_path)
            self.data['date'] = pd.to_datetime(self.data['date'])
            print("Model and data loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error loading resources: {e}")
            self.model = None
            self.data = None
            self.data = None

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


    def get_latest_stats(self, player_name, team_name, opponent_name, date_str, is_home=1):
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
        # We can look up the opponent team as a 'team' in our dataset to get their GA avg.
        # Wait, 'Opponent_GA_Avg_L5' in the row is the rolling GA of the team in 'opponent' column.
        # So if we want stats for 'Arsenal' (who is the opponent), we should look for rows where 'opponent' == 'Arsenal'
        # AND check the 'Opponent_GA_Avg_L5' value.
        # OR, simpler: Look up 'Arsenal' in the 'team' column, and calculate their GA avg?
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
            'Is_Penalty_Taker': is_penalty_taker
        }

        return pd.DataFrame([features])

    def predict(self, player_name, team_name, opponent_name, date_str, is_home=1):
        if self.model is None:
            return None

        input_df = self.get_latest_stats(player_name, team_name, opponent_name, date_str, is_home=is_home)
        if input_df is None:
            return None


        # Predict
        prediction = self.model.predict(input_df)
        return prediction[0]

    def get_teams(self, season="2526"):
        """Returns a list of unique teams for the specified season."""
        if self.data is None:
            return []

        # Check if season column exists
        if 'season' not in self.data.columns:
            # Fallback: return all unique teams if season not found
            return sorted(self.data['team'].unique().tolist())

        # Ensure comparison works regardless of type (int vs str)
        teams = self.data[self.data['season'].astype(str) == str(season)]['team'].unique()
        return sorted(teams.tolist())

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
