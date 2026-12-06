import os
import time

import requests

URL = "http://127.0.0.1:8000/predict"
HEADERS = {"X-API-Key": os.environ["API_KEY"]}
PAYLOAD = {"Age": 34, "Gender": "F", "Neighbourhood": "JARDIM DA PENHA", "Scholarship": 0,
           "Hypertension": 0, "Diabetes": 0, "Alcoholism": 0, "Handicap": 0,
           "SMS_received": 1, "lead_days": 10, "weekday": 2}

for _ in range(10):  # échauffement
    requests.post(URL, json=PAYLOAD, headers=HEADERS).raise_for_status()

lat = []
for _ in range(300):
    t0 = time.perf_counter()
    requests.post(URL, json=PAYLOAD, headers=HEADERS).raise_for_status()
    lat.append((time.perf_counter() - t0) * 1000)

lat.sort()
pct = lambda p: lat[int(len(lat) * p) - 1]
print(f"n={len(lat)}  p50={pct(0.5):.1f} ms  p95={pct(0.95):.1f} ms  p99={pct(0.99):.1f} ms  max={lat[-1]:.1f} ms")