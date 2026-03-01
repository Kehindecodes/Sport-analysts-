import pandas as pd
import joblib
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, mean_absolute_error, r2_score
import numpy as np
import sys

# Add project root to path for Dixon-Coles unpickling
sys.path.append(os.path.dirname(os.path.abspath(__file__))) # src/training
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # src/

def evaluate_models():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    data_dir = os.path.join(base_dir, "data", "processed")

    report_lines = ["# Model Performance Report\n"]
    report_lines.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Dixon-Coles needs specialized evaluation logic
    correct_score_summary = ""

    models_to_eval = [
        {
            "name": "Correct Score Model",
            "model_file": "correct_score_model.pkl",
            "data_file": "raw", # Specialized loading for this
            "type": "exact_score"
        },
        {
            "name": "Match Outcome Model",
            "model_file": "match_outcome_model.pkl",
            "data_file": "training_data_match_outcome.csv",
            "target": "Target",
            "type": "classification",
            "features": [
                'home_prob', 'draw_prob', 'away_prob', 'favorite_prob', 'odds_home_edge',
                'Elo_Diff', 'xG_Diff', 'xGA_Diff', 'SoT_Diff', 'Points_Per_Game_L5_Diff',
                'Net_Goals_Diff', 'Streak_Diff', 'Poss_Diff', 'Conversion_Diff',
                'H2H_Home_Dominance', 'H2H_Draw_Rate'
            ],
            "needs_refined_features": True
        },
        {
            "name": "Asian Handicap Model",
            "model_file": "asian_handicap_model.pkl",
            "data_file": "training_data_asian_handicap.csv",
            "target": "goal_difference",
            "type": "regression",
            "features": [
                'poisson_margin', 'elo_expected_margin', 'xg_diff_combined',
                'gd_combined', 'form_diff', 'attack_diff', 'defense_diff',
                'combined_volatility', 'league_avg_margin'
            ]
        },
        {
            "name": "BTTS Model",
            "model_file": "btts_model.pkl",
            "data_file": "training_data_btts.csv",
            "target": "btts",
            "type": "classification",
            "features": [
                'hybrid_btts_prob', 'poisson_btts_prob', 'zero_zero_risk', 'home_venue_cs_L5',
                'away_venue_fts_L5', 'combined_def_eff', 'home_cs_rate_L5', 'away_fts_rate_L5',
                'combined_poss', 'poss_diff', 'rest_days_combined', 'combined_xga',
                'combined_xg', 'combined_sot', 'away_goal_conversion', 'recent_btts_rate',
                'league_btts_avg', 'elo_diff', 'elo_sum', 'league'
            ]
        },
        {
            "name": "Goals Model",
            "model_file": "goals_model.pkl",
            "data_file": "training_data_goals.csv",
            "target": "total_goals",
            "type": "regression",
            "features": [
                'poisson_total_goals', 'poisson_over25_prob', 'combined_xg',
                'combined_xga', 'combined_total_L5', 'combined_volatility',
                'combined_cs_rate', 'league_avg_goals', 'elo_diff', 'elo_sum'
            ]
        },
        {
            "name": "Shot Prediction Model",
            "model_file": "shot_prediction_model.pkl",
            "data_file": "training_data.csv",
            "target": "Performance_Sh",
            "type": "regression",
            "features": [
                'Avg_Shots_per_90_L5', 'pos', 'Is_Starter', 'Team_xG_Avg_L5',
                'Team_Poss_Avg_L5', 'Opponent_GA_Avg_L5', 'Opponent_Pressing_Avg_L5',
                'Is_Home', 'Is_Penalty_Taker', 'league'
            ]
        },
        {
            "name": "Pass Prediction Model",
            "model_file": "pass_prediction_model.pkl",
            "data_file": "training_data_passes.csv",
            "target": "Passes_Att",
            "type": "regression",
            "features": [
                'avg_passes_last5_per90', 'expected_mins', 'team_possession_last5',
                'team_short_long_ratio', 'opp_ppda_last5', 'opp_def_line_height',
                'home_game', 'is_playmaker', 'pos', 'league'
            ]
        }
    ]

    for m in models_to_eval:
        print(f"Evaluating {m['name']}...")
        report_lines.append(f"## {m['name']}\n")

        model_path = os.path.join(models_dir, m['model_file'])
        data_path = os.path.join(data_dir, m['data_file'])

        # Correct Score doesn't use a single data file check here
        if not os.path.exists(model_path) or (m['type'] != 'exact_score' and not os.path.exists(data_path)):
            report_lines.append(f"**Status**: Model or Data not found.\n")
            continue

        try:
            loaded = joblib.load(model_path)

            # Specialized loading for Correct Score Model
            if m['type'] == "exact_score":
                # Dixon-Coles evaluation (already computed during training or we recompute)
                if isinstance(loaded, dict) and 'eval_results' in loaded:
                    res = loaded['eval_results']
                    report_lines.append(f"**Exact Score Accuracy**: {res['correct_score_accuracy']:.1%}\n")
                    report_lines.append(f"**BTTS Accuracy (Derived)**: {res['btts_accuracy']:.1%}\n")
                    report_lines.append(f"**Outcome Accuracy (Derived)**: {res['match_outcome_accuracy']:.1%}\n")
                    report_lines.append(f"**Over 2.5 Accuracy (Derived)**: {res['over_25_accuracy']:.1%}\n")
                    report_lines.append(f"**Total Test matches**: {res['total_matches']}\n")
                continue

            df = pd.read_csv(data_path)

            if m.get('needs_refined_features'):
                # Handle Match Outcome features
                odds_path = os.path.join(data_dir, "betting_odds.csv")
                if os.path.exists(odds_path):
                    odds_df = pd.read_csv(odds_path)
                    odds_df['date'] = pd.to_datetime(odds_df['date']).dt.normalize()
                    df['date'] = pd.to_datetime(df['date']).dt.normalize()
                    df = pd.merge(df, odds_df, on=['date', 'home_team', 'away_team'], how='left')
                    df['home_prob'] = df['home_prob'].fillna(0.40)
                    df['draw_prob'] = df['draw_prob'].fillna(0.28)
                    df['away_prob'] = df['away_prob'].fillna(0.32)
                    df['favorite_prob'] = df['favorite_prob'].fillna(0.40)
                    df['odds_home_edge'] = df['odds_home_edge'].fillna(0.08)

                # Engineer missing features (from train_match_outcome_model.py)
                df['xG_Diff'] = df['Home_Avg_xG_L5'] - df['Away_Avg_xG_L5']
                df['xGA_Diff'] = df['Home_Avg_GA_L5'] - df['Away_Avg_GA_L5']
                df['SoT_Diff'] = df['Home_Avg_SoT_L5'] - df['Away_Avg_SoT_L5']
                df['Net_Goals_Diff'] = (df['Home_Avg_GF_L5'] - df['Home_Avg_GA_L5']) - (df['Away_Avg_GF_L5'] - df['Away_Avg_GA_L5'])
                df['Streak_Diff'] = df['Home_Streak'] - df['Away_Streak']
                df['Poss_Diff'] = df['Home_Avg_Poss_L5'] - df['Away_Avg_Poss_L5']
                h_conv = df['Home_Avg_GF_L5'] / df['Home_Avg_Sh_L5'].replace(0, 1)
                a_conv = df['Away_Avg_GF_L5'] / df['Away_Avg_Sh_L5'].replace(0, 1)
                df['Conversion_Diff'] = h_conv - a_conv
                total_h2h = df['H2H_Home_Wins_L5'] + df['H2H_Away_Wins_L5'] + df['H2H_Draws_L5'] + 0.01
                df['H2H_Home_Dominance'] = df['H2H_Home_Wins_L5'] / total_h2h
                df['H2H_Draw_Rate'] = df['H2H_Draws_L5'] / total_h2h

            # Handle bundles
            if isinstance(loaded, dict):
                model = loaded.get('model')
                preprocessor = loaded.get('preprocessor')
                features = loaded.get('features', m.get('features'))
            else:
                model = loaded
                preprocessor = None
                features = m.get('features')

            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'], errors='coerce')
                df = df.sort_values('date')

            split_idx = int(len(df) * 0.8)
            test_df = df.iloc[split_idx:].copy()

            # Prepare Features
            if features:
                # Filter for only those that exist
                existing_features = [f for f in features if f in test_df.columns]
                X_test = test_df[existing_features]
                if len(existing_features) < len(features):
                     report_lines.append(f"**Warning**: Missing features: {set(features) - set(existing_features)}\n")
            else:
                X_test = test_df.drop(columns=[m['target'], 'date', 'league'], errors='ignore')

            y_test = test_df[m['target']]

            # Apply preprocessor if bundled
            if preprocessor:
                X_test = preprocessor.transform(X_test)

            # Predict
            y_pred = model.predict(X_test)

            # Overall Metrics
            if m['type'] == 'classification':
                acc = accuracy_score(y_test, y_pred)
                report_lines.append(f"**Overall Accuracy**: {acc:.4f}\n")
            else:
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(np.mean((y_test - y_pred)**2))
                report_lines.append(f"**Overall MAE**: {mae:.4f}\n")
                report_lines.append(f"**Overall RMSE**: {rmse:.4f}\n")

            # Per League Metrics
            if 'league' in test_df.columns:
                report_lines.append("\n### Performance by League\n")
                report_lines.append("| League | Metric | Value | Count |")
                report_lines.append("| :--- | :--- | :--- | :--- |")

                leagues = test_df['league'].unique()
                for league in leagues:
                    league_mask = test_df['league'] == league
                    y_l_test = y_test[league_mask]
                    y_l_pred = y_pred[league_mask]

                    if len(y_l_test) == 0: continue

                    if m['type'] == 'classification':
                        score = accuracy_score(y_l_test, y_l_pred)
                        metric_name = "Accuracy"
                    else:
                        score = mean_absolute_error(y_l_test, y_l_pred)
                        metric_name = "MAE"

                    report_lines.append(f"| {league} | {metric_name} | {score:.4f} | {len(y_l_test)} |")

            report_lines.append("\n")

        except Exception as e:
            report_lines.append(f"**Error**: {e}\n")
            print(f"Error evaluating {m['name']}: {e}")

    # Save Report
    report_path = os.path.join(base_dir, "model_performance_report.md")
    with open(report_path, "w") as f:
        f.writelines(report_lines)

    print(f"Report saved to {report_path}")

if __name__ == "__main__":
    evaluate_models()
