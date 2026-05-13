"""
Bulk-ingest demo images into the FASH.io pipeline.

Usage:
    python scripts/bulk_ingest.py [--count 150] [--workers 4] [--host http://localhost:8000]

Picks N images at random from demo_images/, POSTs each to /ingest with
limited concurrency so the server isn't overwhelmed, and prints a live
progress bar + final summary.
"""

import argparse
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--count",   type=int, default=150)
parser.add_argument("--workers", type=int, default=3)
parser.add_argument("--host",    default="http://localhost:8000")
args = parser.parse_args()

DEMO_DIR = Path(__file__).parent.parent / "demo_images"
images = sorted(DEMO_DIR.glob("*.jpg"))
if not images:
    print("No images found in demo_images/")
    sys.exit(1)

random.seed(42)
selected = random.sample(images, min(args.count, len(images)))

# ---------------------------------------------------------------------------
# Ingest worker
# ---------------------------------------------------------------------------

def ingest(path: Path) -> dict:
    with open(path, "rb") as f:
        data = f.read()
    try:
        r = requests.post(
            f"{args.host}/ingest",
            files={"file": (path.name, data, "image/jpeg")},
            timeout=30,
        )
        r.raise_for_status()
        result = r.json()
        return {
            "name": path.name,
            "ok": True,
            "category": result.get("category", "?"),
            "confidence": result.get("category_confidence", 0),
            "duplicate": result.get("is_duplicate", False),
            "latency_ms": result.get("latency", {}).get("total_ms", 0),
        }
    except Exception as exc:
        return {"name": path.name, "ok": False, "error": str(exc)[:80]}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

print(f"Ingesting {len(selected)} images with {args.workers} workers ...\n")

results = []
ok = dup = fail = 0
t_start = time.perf_counter()

with ThreadPoolExecutor(max_workers=args.workers) as pool:
    futures = {pool.submit(ingest, p): p for p in selected}
    for i, future in enumerate(as_completed(futures), 1):
        r = future.result()
        results.append(r)
        if r["ok"]:
            if r["duplicate"]:
                dup += 1
                tag = "DUP"
            else:
                ok += 1
                tag = "OK "
            bar = "#" * (i * 30 // len(selected))
            print(
                f"\r[{bar:<30}] {i}/{len(selected)}  "
                f"{tag}  {r['name']:>10}  "
                f"{r.get('category','?'):<20}  "
                f"{r.get('confidence',0)*100:5.1f}%  "
                f"{r.get('latency_ms',0):6.0f}ms",
                end="", flush=True,
            )
        else:
            fail += 1
            print(f"\n  FAIL {r['name']}: {r.get('error','')}")

elapsed = time.perf_counter() - t_start
latencies = [r["latency_ms"] for r in results if r["ok"]]
avg_lat = sum(latencies) / len(latencies) if latencies else 0

print(f"\n\n{'='*60}")
print(f"  Total:      {len(selected)}")
print(f"  Ingested:   {ok}")
print(f"  Duplicates: {dup}")
print(f"  Failed:     {fail}")
print(f"  Elapsed:    {elapsed:.1f}s  ({elapsed/len(selected)*1000:.0f}ms/image avg)")
print(f"  Latency:    {avg_lat:.0f}ms avg per request")
print(f"{'='*60}")
