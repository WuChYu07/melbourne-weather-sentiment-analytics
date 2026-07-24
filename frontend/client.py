"""
ChengYuan Wu, 1733129
Testing API with frontend
"""
import requests
import pandas as pd

BASE_URL = "http://<backend pod ip>:8080"

def get_health_status():
    r = requests.get(f"{BASE_URL}/health")
    return r.json()