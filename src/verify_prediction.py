import pandas as pd
import joblib
import numpy as np

def verify_prediction():
    print("Loading model...")
    try:
        model = joblib.load("models/shot_prediction_model.pkl")
    except FileNotFoundError:
        print("Model not found.")
        return

    # Create a sample player input
    # Scenario: A Forward (FW) who averages 3.5 shots per 90, playing for a dominant team (60% poss, 2.1 xG)
    # against a weak opponent (2.0 GA avg, low pressing). Playing at Home. Started.

    sample_data = {
        'Avg_Shots_per_90_L5': [3.5],
        'pos': ['FW'],
        'Is_Starter': [1],
        'Team_xG_Avg_L5': [2.1],
        'Team_Poss_Avg_L5': [60.0],
        'Opponent_GA_Avg_L5': [2.0],
        'Opponent_Pressing_Avg_L5': [10.0], # Low pressing actions
        'Is_Home': [1]
    }

    df_sample = pd.DataFrame(sample_data)

    print("\nSample Input:")
    print(df_sample)

    # Predict
    prediction = model.predict(df_sample)
    print(f"\nPredicted Shots: {prediction[0]:.2f}")

    # Scenario 2: Defensive Midfielder (DM), 0.5 shots avg, Away, Strong Opponent
    sample_data_2 = {
        'Avg_Shots_per_90_L5': [0.5],
        'pos': ['DM'],
        'Is_Starter': [1],
        'Team_xG_Avg_L5': [1.0],
        'Team_Poss_Avg_L5': [40.0],
        'Opponent_GA_Avg_L5': [0.8],
        'Opponent_Pressing_Avg_L5': [25.0],
        'Is_Home': [0]
    }
    df_sample_2 = pd.DataFrame(sample_data_2)
    prediction_2 = model.predict(df_sample_2)
    print(f"\nScenario 2 (DM, Away vs Strong): Predicted Shots: {prediction_2[0]:.2f}")

if __name__ == "__main__":
    verify_prediction()
