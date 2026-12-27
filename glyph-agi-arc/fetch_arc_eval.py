#!/usr/bin/env python3
"""Fetch the first N official fchollet/ARC-AGI evaluation tasks (sorted alphabetically)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request


API_URL = "https://api.github.com/repos/fchollet/ARC-AGI/contents/data/evaluation"
DATA_DIR = Path(__file__).resolve().parent / "data" / "eval20"


def fetch_eval_tasks(count: int = 20, out_dir: Path = DATA_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(API_URL, headers={"User-Agent": "glyph-agi-arc"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        entries = json.loads(resp.read().decode("utf-8"))

    json_entries = sorted(
        (e for e in entries if e.get("name", "").endswith(".json") and e.get("download_url")),
        key=lambda e: e["name"],
    )[:count]

    saved: list[Path] = []
    for entry in json_entries:
        dest = out_dir / entry["name"]
        if dest.exists() and dest.stat().st_size > 0:
            saved.append(dest)
            continue
        f_req = urllib.request.Request(entry["download_url"], headers={"User-Agent": "glyph-agi-arc"})
        with urllib.request.urlopen(f_req, timeout=30) as f_resp:
            raw = f_resp.read()
        # Validate JSON structure before saving
        parsed = json.loads(raw.decode("utf-8"))
        if "train" not in parsed or "test" not in parsed:
            raise ValueError(f"Invalid ARC task format in {entry['name']}")
        dest.write_bytes(raw)
        saved.append(dest)
    return saved


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch official ARC-AGI evaluation tasks")
    p.add_argument("--count", type=int, default=20)
    args = p.parse_args()
    paths = fetch_eval_tasks(count=args.count)
    print(f"Fetched {len(paths)} official ARC-AGI evaluation tasks into {DATA_DIR}")
    print("First 3:", [p.name for p in paths[:3]])
    print("Last 3: ", [p.name for p in paths[-3:]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
