"""Download the full paper-v4 MIMII dev set from official Zenodo.

Same source and range-request/CRC-verified machinery as v3
(src/download_mimii_v3.py; DCASE 2020 Task 2 dev, Zenodo 3678171,
derived from MIMII, CC BY-SA 4.0), but with no caps: every train
normal clip (434-968 per machine-id) and every test clip for
fan/pump/slider/valve x ids 00/02/04/06. Files already present from
v2/v3 are reused, so only the missing blocks are fetched.
Metadata goes to data_mimii/metadata_v4.csv; the v3 protocol
(first 150 train, next 50 validation, first 50/50 test per id)
remains reproducible from the same ordering.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from download_mimii import OUT, PAT  # noqa: E402
from download_mimii_v3 import (UA, ZENODO_API, download_block,  # noqa: E402
                               zip_entries)

MACHINES = ["fan", "pump", "slider", "valve"]
IDS = ["00", "02", "04", "06"]


def select(machine: str, entries: list[dict]) -> list[dict]:
    """All clips for the four ids, in zip (sorted-name) order."""
    counts: dict[tuple, int] = {}
    rows = []
    for e in entries:
        m = re.search(r"/(train|test)/" + PAT.pattern, e["name"])
        if not m:
            continue
        split, label, mid = m.group(1), m.group(2), m.group(3)
        if mid not in IDS:
            continue
        counts[(split, label, mid)] = counts.get((split, label, mid), 0) + 1
        rows.append({"path": e["name"], "machine": machine, "split": split,
                     "label": 0 if label == "normal" else 1,
                     "machine_id": mid, "entry": e})
    print(machine, {k: v for k, v in sorted(counts.items())}, flush=True)
    return rows


if __name__ == "__main__":
    with urllib.request.urlopen(
            urllib.request.Request(ZENODO_API, headers=UA),
            timeout=60) as r:
        record = json.load(r)
    files = {f["key"]: f for f in record["files"]}

    all_rows, jobs = [], []
    for machine in MACHINES:
        info = files[f"dev_data_{machine}.zip"]
        url, size = info["links"]["self"], info["size"]
        rows = select(machine, zip_entries(url, size))
        all_rows += rows
        run: list[dict] = []
        for row in rows + [None]:
            dest = OUT / row["path"] if row else None
            missing = row is not None and not (
                dest.exists() and dest.stat().st_size > 100_000)
            adjacent = (run and row is not None
                        and row["entry"]["lho"] == run[-1]["entry"]["end"])
            if missing and (not run or adjacent):
                run.append(row)
            else:
                if run:
                    jobs.append((url, run))
                run = [row] if missing else []
    # Chunk long runs so extracted clips survive an interrupted run,
    # and fetch train blocks before test blocks. Thread count is
    # modest: Zenodo throttles aggregate bandwidth hard at high
    # connection counts (observed 2026-12-31).
    jobs = [(url, run[i:i + 25]) for url, run in jobs
            for i in range(0, len(run), 25)]
    jobs.sort(key=lambda j: 0 if j[1][0]["split"] == "train" else 1)
    total_bytes = sum(r[-1]["entry"]["end"] - r[0]["entry"]["lho"]
                      for _, r in jobs)
    print(f"selected {len(all_rows)}, download blocks {len(jobs)}, "
          f"compressed bytes to fetch {total_bytes / 1e6:.0f} MB",
          flush=True)

    fetched = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for n in ex.map(download_block, jobs):
            fetched += n
            print(f"extracted {fetched} clips", flush=True)

    missing = [r["path"] for r in all_rows
               if not (OUT / r["path"]).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} files still missing")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "metadata_v4.csv", "w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["path", "machine", "split", "label",
                            "machine_id"])
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    print(f"done {len(all_rows)} clips, fetched {fetched} new, "
          f"reused {len(all_rows) - fetched} -> {OUT}/metadata_v4.csv",
          flush=True)
