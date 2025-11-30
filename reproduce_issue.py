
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
    # Test with the previously missing player
    test_api_endpoint("Martín Zubimendi")

    # Test with URL encoded version
    test_api_endpoint("Mart%C3%ADn+Zubimendi")

    # Test with another player
    test_api_endpoint("Aarón Martín")
