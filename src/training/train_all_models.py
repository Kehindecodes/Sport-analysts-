import subprocess
import sys
import os

def run_script(script_name):
    print(f"==================================================")
    print(f"Running {script_name}...")
    print(f"==================================================")
    try:
        # Assuming scripts are in the same directory as this file (src/)
        script_path = os.path.join(os.path.dirname(__file__), script_name)
        result = subprocess.run([sys.executable, script_path], check=True, capture_output=False)
        print(f"Successfully ran {script_name}")
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}: {e}")
        sys.exit(1)

def main():
    print("Starting full model retraining...")

    # 1. Train Shot Prediction Model - DISABLED due to missing player stats
    # run_script("model.py")

    # 2. Train Pass Prediction Model - DISABLED due to missing player stats
    # run_script("train_pass_model.py")

    # 3. Train BTTS Model
    run_script("train_btts_model.py")

    # 4. Train Goals Model
    run_script("train_goals_model.py")

    # 5. Train Corners Model
    run_script("train_corners_model.py")

    # 6. Train Match Outcome Model
    run_script("train_match_outcome_model.py")

    # 7. Train Asian Handicap Model
    run_script("train_asian_handicap_model.py")

    # 8. Train Correct Score Model (Dixon-Coles)
    run_script("train_correct_score_model.py")

    print("==================================================")
    print("All models retrained successfully!")
    print("==================================================")

if __name__ == "__main__":
    main()
