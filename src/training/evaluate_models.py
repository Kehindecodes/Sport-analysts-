import pandas as pd
import joblib
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, mean_absolute_error
import numpy as np

def evaluate_models():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    data_dir = os.path.join(base_dir, "data", "processed")

    report_lines = ["# Model Performance Report\n"]
    report_lines.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    models_to_eval = [
        {
            "name": "BTTS Model",
            "model_file": "btts_model.pkl",
            "data_file": "training_data_btts.csv",
            "target": "btts",
            "type": "classification"
        },
        {
            "name": "Goals Model",
            "model_file": "goals_model.pkl",
            "data_file": "training_data_goals.csv",
            "target": "total_goals",
            "type": "regression"
        },
        {
            "name": "Corners Model",
            "model_file": "corners_model.pkl",
            "data_file": "training_data_corners.csv",
            "target": "team_corners",
            "type": "regression",
            "features": [
                'opp_corners_conceded',
                'team_shots_on_target',
                'implied_total_goals',
                'goal_supremacy',
                'team_possession',
                'team_crosses',
                'is_home'
            ]
        },
        {
            "name": "Shot Prediction Model",
            "model_file": "shot_prediction_model.pkl",
            "data_file": "training_data.csv",
            "target": "Performance_Sh",
            "type": "regression"
        },
        {
            "name": "Pass Prediction Model",
            "model_file": "pass_prediction_model.pkl",
            "data_file": "training_data_passes.csv",
            "target": "Passes_Att",
            "type": "regression"
        }
    ]

    for m in models_to_eval:
        print(f"Evaluating {m['name']}...")
        report_lines.append(f"## {m['name']}\n")

        model_path = os.path.join(models_dir, m['model_file'])
        data_path = os.path.join(data_dir, m['data_file'])

        if not os.path.exists(model_path) or not os.path.exists(data_path):
            report_lines.append(f"**Status**: Model or Data not found.\n")
            continue

        try:
            model = joblib.load(model_path)
            df = pd.read_csv(data_path)

            # Ensure league column exists
            if 'league' not in df.columns:
                report_lines.append(f"**Warning**: 'league' column missing in training data. Cannot evaluate per league.\n")
                continue

            # Filter for test set?
            # Ideally we should use a held-out test set.
            # But for this report, we might just evaluate on the whole dataset or split again.
            # Let's split again using same logic as training (last 20% usually).
            # Assuming time-sorted.

            if 'date' in df.columns:
                df = df.sort_values('date')

            split_idx = int(len(df) * 0.8)
            test_df = df.iloc[split_idx:].copy()

            # Prepare Features
            X_test = test_df

            # If specific features are defined, filter them
            if "features" in m:
                # Check if all features exist
                missing = [f for f in m["features"] if f not in X_test.columns]
                if missing:
                    report_lines.append(f"**Warning**: Missing features for evaluation: {missing}\n")
                    continue
                X_test = X_test[m["features"]]

            y_test = test_df[m['target']]
            y_test = test_df[m['target']]

            # Predict
            y_pred = model.predict(X_test)

            # Overall Metrics
            if m['type'] == 'classification':
                acc = accuracy_score(y_test, y_pred)
                report_lines.append(f"**Overall Accuracy**: {acc:.4f}\n")
            else:
                mae = mean_absolute_error(y_test, y_pred)
                report_lines.append(f"**Overall MAE**: {mae:.4f}\n")

            # Per League Metrics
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
