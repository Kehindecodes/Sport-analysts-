import os
import joblib
import traceback

def inspect_pickle(path):
    print(f"Inspecting {path}...")
    try:
        # We don't necessarily need to load it if we just want to grep for the string
        # but joblib.load is standard.
        # If it fails with ModuleNotFoundError, we know for sure.
        model = joblib.load(path)
        print(f"  Successfully loaded {path}")
    except ModuleNotFoundError as e:
        print(f"  FAILED to load {path}: {e}")
    except Exception as e:
        print(f"  Error loading {path}: {e}")
        traceback.print_exc()

models_dir = "src/models"
for f in os.listdir(models_dir):
    if f.endswith(".pkl"):
        inspect_pickle(os.path.join(models_dir, f))
