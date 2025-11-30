
import sys
import os
from fastapi import HTTPException

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

# Import the endpoint function from api.py
from api import get_player_team

def test_api_endpoint(name):
    print(f"Testing API endpoint with name: '{name}'")
    try:
        # The endpoint returns a dict {"team": team_name}
        result = get_player_team(name)
        print(f"Result for '{name}': {result}")
    except HTTPException as e:
        print(f"HTTPException for '{name}': {e.detail}")
    except Exception as e:
        print(f"Error for '{name}': {e}")

if __name__ == "__main__":
    # Test with correct name (should work)
    test_api_endpoint("Aarón Martín")

    # Test with URL encoded name (should now work)
    # Aarón Martín -> Aar%C3%B3n+Mart%C3%ADn
    test_api_endpoint("Aar%C3%B3n+Mart%C3%ADn")

    # Test with partially encoded
    test_api_endpoint("Aarón+Martín")
