import json
import urllib.request
from pathlib import Path

ROOT = "http://127.0.0.1:8000"


def get(path):
    with urllib.request.urlopen(ROOT + path, timeout=30) as r:
        return json.load(r)


def post(path, payload):
    req = urllib.request.Request(
        ROOT + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


metrics = get("/metrics")
print("generated_at", metrics["generated_at"])
for mod in ("essay", "code"):
    best = metrics[mod]["best_model"]
    row = next(m for m in metrics[mod]["models"] if m["key"] == best)
    print(mod, "best", best, "f1", round(row["f1"], 4), "acc", round(row["accuracy"], 4))
print("dense features", len(metrics["essay"]["dense_features"]))

text = Path("data/samples/sample_essay_ai.txt").read_text(encoding="utf-8")
res = post("/analyze", {"text": text, "mode": "auto"})
print("verdict", res["verdict"]["label"], res["verdict"]["ai_percent"], "risk", res["verdict"]["risk"])
print("features", len(res["features"]))
print("tells", [(t["key"], t["count"], t.get("density")) for t in res.get("tells", [])])
print("elapsed_ms", res["telemetry"]["elapsed_ms"], "segments", len(res["segments"]))
