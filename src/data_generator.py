import json
import random
from datetime import datetime, timedelta

num_entries = 100000
start_time = datetime(2025, 7, 12, 0, 0, 0)
sensors = [f"sensor-{i}" for i in range(1, 16)]
anomaly_rate = 0.2

data = []
for _ in range(num_entries):
    offset_seconds = random.randint(0, 48 * 3600)
    entry = {
        "timestamp": (start_time + timedelta(seconds=offset_seconds)).strftime("%Y-%m-%dT%H:%M:%S"),
        "source": random.choice(sensors),
        "value": round(random.uniform(5.0, 25.0), 2),
        "status": "ok",
        "anomaly": 1 if random.random() < anomaly_rate else 0
    }
    data.append(entry)

random.shuffle(data)

with open("dummy_stream_100k.json", "w") as f:
    json.dump(data, f, indent=2)
