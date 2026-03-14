import subprocess
import sys
import os

def run_script(script_name):
    print(f"==================================================")
    print(f"Running {script_name}...")
    print(f"==================================================")
    try:
        script_path = os.path.join(os.path.dirname(__file__), script_name)
        subprocess.run([sys.executable, script_path], check=True)
        print(f"Successfully ran {script_name}")
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}: {e}")
        sys.exit(1)

def main():
    # 0. Merge local schedules into historical_schedules.csv
    run_script("merge_local_schedules.py")

    # 1. Preprocess Shots (preprocessing.py) - DISABLED due to missing player_stats.csv
    # run_script("preprocessing.py")

    # 2. Preprocess Passes - DISABLED due to missing player_stats.csv
    # run_script("preprocessing_passes.py")

    # 3. Preprocess BTTS
    run_script("preprocessing_btts.py")

    # 4. Preprocess Goals
    run_script("preprocessing_goals.py")

    # 5. Preprocess Corners
    run_script("preprocessing_corners.py")

    # 6. Preprocess Match Outcome
    run_script("preprocessing_match_outcome.py")

    # 7. Add Elo and Derived Features
    run_script("add_elo_to_training.py")

    # 8. Preprocess Asian Handicap
    run_script("preprocessing_asian_handicap.py")

    print("==================================================")
    print("All data preprocessed successfully!")
    print("==================================================")

if __name__ == "__main__":
    main()
