import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def train_match_outcome_model():
    print("Loading training data...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}. Please run preprocessing first.")

    df = pd.read_csv(data_path)

    # Sort by date to ensure time-based splitting if we wanted,
    # but random split is often used in simple examples.
    # For sports, time-series split is better.
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    # Encode Teams
    print("Encoding teams...")
    le_home = LabelEncoder()
    le_away = LabelEncoder()

    # Fit on all available teams to cover as much as possible
    all_teams = pd.concat([df['home_team'], df['away_team']]).unique()
    le_team = LabelEncoder()
    le_team.fit(all_teams)

    df['HomeTeam_Code'] = le_team.transform(df['home_team'])
    df['AwayTeam_Code'] = le_team.transform(df['away_team'])

    # Define Features
    # We use the rolling stats + H2H + Team Codes + Streak + Venue Stats
    feature_cols = [col for col in df.columns if 'Avg' in col or 'H2H' in col or 'Code' in col or 'Streak' in col or 'Venue' in col]

    if not feature_cols:
        raise ValueError("No features found matching the selection criteria")

    if 'Target' not in df.columns:
        raise ValueError("Target column not found in data")

    print(f"Features: {feature_cols}")

    X = df[feature_cols]
    y = df['Target']

    # Check for missing values
    if X.isnull().any().any():
        print(f"Warning: Missing values detected in features. Rows with NaN: {X.isnull().any(axis=1).sum()}")
        X = X.fillna(X.mean())  # or drop: X = X.dropna()

    if y.isnull().any():
        raise ValueError(f"Target contains {y.isnull().sum()} missing values")

    # Split Data (Time-based split: Train on past, Test on future)
    # Let's use last 20% for testing
    split_index = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")

    # Initialize Models
    print("Initializing models...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    lr_model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, random_state=42)

    # Ensemble
    ensemble_model = VotingClassifier(
        estimators=[
            ('xgb', xgb_model),
            ('rf', rf_model),
            ('lr', lr_model)
        ],
        voting='soft'
    )

    # Train
    print("Training ensemble model...")
    ensemble_model.fit(X_train, y_train)

    # Evaluate
    print("Evaluating model...")
    y_pred = ensemble_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save Model and Encoder
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    joblib.dump(ensemble_model, os.path.join(models_dir, "match_outcome_model.pkl"), compress=3)
    joblib.dump(le_team, os.path.join(models_dir, "team_label_encoder.pkl"), compress=3)

    print("Model and encoders saved.")

if __name__ == "__main__":
    train_match_outcome_model()
