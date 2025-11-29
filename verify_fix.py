import sys
import os

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from inference import ShotPredictor

def verify():
    print("Initializing ShotPredictor...")
    try:
        predictor = ShotPredictor()
    except Exception as e:
        print(f"Failed to initialize ShotPredictor: {e}")
        return

    print("Testing get_teams()...")
    try:
        teams = predictor.get_teams()
        print(f"Successfully retrieved {len(teams)} teams.")
        if len(teams) > 0:
            print(f"First 5 teams: {teams[:5]}")
        else:
            print("Warning: No teams returned.")
    except Exception as e:
        print(f"FAILED: get_teams() raised an exception: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify()
