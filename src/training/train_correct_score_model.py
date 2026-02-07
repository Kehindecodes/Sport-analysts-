"""
Train and evaluate the Dixon-Coles Correct Score Model.

Uses existing preprocessed data to train rho parameters per league
and evaluates prediction accuracy.
"""

import pandas as pd
import numpy as np
import os
import sys
import joblib

# Add parent to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.correct_score_model import DixonColesModel


def load_training_data():
    """Load and prepare training data with xG and actual goals."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Load schedule data with xG
    raw_dir = os.path.join(base_dir, "data", "raw")

    all_matches = []

    league_dirs = ['ENG_Premier_League', 'ESP_La_Liga', 'GER_Bundesliga',
                   'ITA_Serie_A', 'FRA_Ligue_1']

    for league_dir in league_dirs:
        schedule_path = os.path.join(raw_dir, league_dir, "schedule.csv")
        if os.path.exists(schedule_path):
            df = pd.read_csv(schedule_path)
            df['league'] = league_dir
            all_matches.append(df)
            print(f"Loaded {len(df)} matches from {league_dir}")

    if not all_matches:
        print("No schedule data found!")
        return None

    matches = pd.concat(all_matches, ignore_index=True)

    # Parse date
    matches['date'] = pd.to_datetime(matches['date'], errors='coerce')
    matches = matches.dropna(subset=['date'])

    # Parse scores
    if 'score' in matches.columns:
        # Extract home and away goals from score like "2-1" or "2–1"
        scores = matches['score'].str.replace('–', '-').str.split('-', expand=True)
        matches['home_goals'] = pd.to_numeric(scores[0], errors='coerce')
        matches['away_goals'] = pd.to_numeric(scores[1], errors='coerce')

    # Get xG columns
    if 'home_xg' in matches.columns:
        matches['home_xg'] = pd.to_numeric(matches['home_xg'], errors='coerce')
    elif 'home_xG' in matches.columns:
        matches['home_xg'] = pd.to_numeric(matches['home_xG'], errors='coerce')

    if 'away_xg' in matches.columns:
        matches['away_xg'] = pd.to_numeric(matches['away_xg'], errors='coerce')
    elif 'away_xG' in matches.columns:
        matches['away_xg'] = pd.to_numeric(matches['away_xG'], errors='coerce')

    # Drop rows without essential data
    matches = matches.dropna(subset=['home_goals', 'away_goals', 'home_xg', 'away_xg'])

    # Sort by date
    matches = matches.sort_values('date')

    print(f"\nTotal matches with complete data: {len(matches)}")

    return matches


def train_correct_score_model():
    """Train the Dixon-Coles model and evaluate."""
    print("=" * 60)
    print("DIXON-COLES CORRECT SCORE MODEL TRAINING")
    print("=" * 60)

    # Load data
    matches = load_training_data()
    if matches is None or len(matches) < 100:
        print("Insufficient data for training!")
        return

    # Initialize model
    model = DixonColesModel(max_goals=6)

    # Time-based split (80/20)
    split_idx = int(len(matches) * 0.8)
    train_df = matches.iloc[:split_idx]
    test_df = matches.iloc[split_idx:]

    print(f"\nTrain: {len(train_df)} matches")
    print(f"Test: {len(test_df)} matches")

    # Estimate league-specific rho values
    print("\n" + "=" * 60)
    print("ESTIMATING RHO PARAMETERS")
    print("=" * 60)
    model.estimate_league_rhos(train_df)

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    eval_results = model.evaluate_predictions(test_df)

    print(f"\n**Correct Score Accuracy: {eval_results['correct_score_accuracy']:.1%}**")
    print(f"**BTTS Accuracy: {eval_results['btts_accuracy']:.1%}**")
    print(f"**Match Outcome Accuracy: {eval_results['match_outcome_accuracy']:.1%}**")
    print(f"**Over 2.5 Accuracy: {eval_results['over_25_accuracy']:.1%}**")
    print(f"Total Test Matches: {eval_results['total_matches']}")

    # Compare derived probabilities with existing models
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION WITH EXISTING MODELS")
    print("=" * 60)

    # Sample prediction
    sample_matches = test_df.head(5)
    print("\nSample Predictions:")

    for _, row in sample_matches.iterrows():
        pred = model.predict_match(row['home_xg'], row['away_xg'], row['league'])
        actual_score = f"{int(row['home_goals'])}-{int(row['away_goals'])}"
        pred_score = pred['top_scorelines'][0][0]

        print(f"\n  {row['home_team']} vs {row['away_team']}")
        print(f"  Actual: {actual_score}")
        print(f"  Predicted: {pred_score} ({pred['top_scorelines'][0][1]:.1%})")
        print(f"  BTTS: {pred['btts']:.1%}, Over 2.5: {pred['goals']['over_2.5']:.1%}")
        print(f"  1X2: H {pred['outcome']['home_win']:.1%} / D {pred['outcome']['draw']:.1%} / A {pred['outcome']['away_win']:.1%}")

    # Save model
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    model_bundle = {
        'model': model,
        'league_rhos': model.league_rho,
        'default_rho': model.default_rho,
        'eval_results': eval_results
    }

    model_path = os.path.join(models_dir, "correct_score_model.pkl")
    joblib.dump(model_bundle, model_path, compress=3)
    print(f"\nModel saved to {model_path}")

    return model, eval_results


if __name__ == "__main__":
    train_correct_score_model()
