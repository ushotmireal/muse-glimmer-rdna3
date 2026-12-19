"""Local benchmark utilities. Store only numeric measurements and hashes."""
import hashlib
import json
import os
import urllib.request
from pathlib import Path

WORK = Path(__file__).resolve().parents[1] / "work" / "bench"
PORT = int(os.environ.get("PORT", "8000"))
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api(route, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/{route}", data,
                                 {"Content-Type": "application/json"})
    with client.open(req, timeout=300) as response:
        return json.load(response)


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
