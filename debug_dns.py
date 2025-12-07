import socket
import requests
import sys

print(f"Python executable: {sys.executable}")
hostname = "api.the-odds-api.com"

print(f"Attempting to resolve {hostname}...")
try:
    info = socket.getaddrinfo(hostname, 443)
    print(f"SUCCESS: Resolved {hostname} to {[x[4][0] for x in info]}")
except Exception as e:
    print(f"FAILURE: Could not resolve {hostname}: {e}")

print(f"Attempting to GET https://{hostname}...")
try:
    resp = requests.get(f"https://{hostname}", timeout=5)
    print(f"SUCCESS: GET Request returned {resp.status_code}")
except Exception as e:
    print(f"FAILURE: GET Request failed: {e}")
