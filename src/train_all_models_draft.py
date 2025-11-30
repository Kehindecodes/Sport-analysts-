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

    # 1. Train Shot Prediction Model (src/model.py)
    run_script("model.py")

    # 2. Train Pass Prediction Model (src/train_pass_model.py - wait, need to check name)
    # Let's check the file list first to be sure of names.
    # Based on previous context:
    # src/model.py -> Shot Model
    # src/train_pass_model.py -> Pass Model (need to verify)
    # src/train_btts_model.py -> BTTS Model
    # src/train_goals_model.py -> Goals Model
    # src/train_corners_model.py -> Corners Model

    # I will verify filenames in the next step before finalizing this list.
    pass

if __name__ == "__main__":
    main()
