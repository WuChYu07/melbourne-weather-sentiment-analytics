"""
Melbourne sentiment analytics (my part of a group project).
Testing API with frontend
"""
import requests

BASE_URL = "http://<backend pod ip>:8080"

def get_health_status():
    r = requests.get(f"{BASE_URL}/health")
    return r.json()