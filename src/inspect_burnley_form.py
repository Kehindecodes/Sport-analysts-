import pandas as pd
import os
import sys

def inspect_burnley_form():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "processed", "training_data_match_outcome.csv")

    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])

    team = "Crystal Palace"
    date = pd.to_datetime("2025-12-03")

    print(f"Inspecting matches for {team} before {date}")

    # Filter matches involving Burnley
    matches = df[
        ((df['home_team'] == team) | (df['away_team'] == team)) &
        (df['date'] < date)
    ].sort_values('date', ascending=False).head(10)

    if matches.empty:
        print("No matches found.")
        return

    print(f"\nLast 10 Matches for {team}:")
    for idx, row in matches.iterrows():
        is_home = row['home_team'] == team
        opponent = row['away_team'] if is_home else row['home_team']
        gf = row['Home_Avg_GF_L5'] if is_home else row['Away_Avg_GF_L5'] # This is the avg entering the match
        # We want the ACTUAL result of this match
        # The dataset has 'Target' (2=Home, 1=Draw, 0=Away)
        # But we want the score. The processed data might not have raw score columns if we dropped them.
        # Let's check columns.

        # Wait, the processed data has 'Home_Avg_...' which are the features *entering* the match.
        # To see the actual result, we need to infer it or look at the raw data.
        # But we can see the 'Target'.

        result_str = "?"
        if row['Target'] == 2: result_str = "Home Win"
        elif row['Target'] == 1: result_str = "Draw"
        elif row['Target'] == 0: result_str = "Away Win"

        outcome = "Win" if (is_home and row['Target'] == 2) or (not is_home and row['Target'] == 0) else \
                  "Loss" if (is_home and row['Target'] == 0) or (not is_home and row['Target'] == 2) else "Draw"

        print(f"{row['date'].date()}: vs {opponent} ({'Home' if is_home else 'Away'}) - Result: {outcome} ({result_str})")
        # We can't see the exact score in the processed file easily unless we kept it.
        # But we can check the 'Avg' stats of the *next* match to see how they updated.

if __name__ == "__main__":
    inspect_burnley_form()
