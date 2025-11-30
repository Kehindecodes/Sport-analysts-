import joblib
import pandas as pd
import os

def test_zero_features():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "models", "btts_model.pkl")

    print(f"Loading model from {model_path}...")
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print("Model not found.")
        return

    features = [
        'home_xg_last5_avg',
        'away_xga_last5_avg',
        'home_btts_last10_pct',
        'h2h_btts_last5_rate',
        'away_goals_last5_avg',
        'home_clean_sheet_last5_pct',
        'is_home',
        'home_possession_diff_last5',
        'away_btts_last5_away_pct',
        'league'
    ]

    # Create a DataFrame with zeros
    data = {feat: [0] for feat in features}
    data['league'] = ['ENG-Premier League'] # Categorical needs a value
    data['is_home'] = [1]

    df = pd.DataFrame(data)

    print("Testing with zero features:")
    print(df)

    prob = model.predict_proba(df)[0][1]
    pred = model.predict(df)[0]

    print(f"Probability: {prob}")
    print(f"Prediction: {pred}")

if __name__ == "__main__":
    test_zero_features()
