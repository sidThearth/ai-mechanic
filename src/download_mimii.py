"""Download a small deterministic MIMII subset (DCASE 2020 dev layout).

Source dataset: DCASE 2020 Challenge Task 2 Development Dataset
(Zenodo 3678171), derived from MIMII (Zenodo 3384388, CC BY-SA 4.0)
and ToyADMOS. We use only the MIMII-derived fan and pump machines.
Files are fetched individually from a Hugging Face mirror of that
exact layout because the Zenodo zips are 1.0-1.4 GB per machine and
range throughput from Zenodo was ~200 KB/s in this environment;
the mirror is transport only, provenance/citation stay with Zenodo.

Subset (deterministic, first-N by filename, no cherry-picking):
fan + pump, machine ids 00 and 02, train normal 150/id
(100 train + 50 validation split later), test normal 75/id,
test anomaly 75/id (or all if fewer).
"""
from __future__ import annotations

import csv
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data_mimii"
REPO = "LakoreAI/stgram-mfn-dcase2020-dev"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
MACHINES = ["fan", "pump"]
IDS = ["00", "02"]
CAPS = {("train", "normal"): 150, ("test", "normal"): 75,
        ("test", "anomaly"): 75}
PAT = re.compile(r"(normal|anomaly)_id_(\d+)_(\d+)\.wav$")


def list_dir(path: str) -> list[str]:
    url, names = f"{API}/{path}", []
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "ai-mechanic"})
        with urllib.request.urlopen(req, timeout=60) as r:
            names += [x["path"] for x in json.load(r)]
            link = r.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return names


def select() -> list[dict]:
    rows = []
    for machine in MACHINES:
        for split in ("train", "test"):
            paths = sorted(list_dir(f"{machine}/{split}"))
            counts: dict[tuple, int] = {}
            for p in paths:
                m = PAT.search(p)
                if not m:
                    continue
                label, mid = m.group(1), m.group(2)
                if mid not in IDS:
                    continue
                key = (split, label, mid)
                if counts.get(key, 0) >= CAPS[(split, label)]:
                    continue
                counts[key] = counts.get(key, 0) + 1
                rows.append({"path": p, "machine": machine, "split": split,
                             "label": 0 if label == "normal" else 1,
                             "machine_id": mid})
            print(machine, split, {k: v for k, v in counts.items()})
    return rows


def fetch(row: dict) -> str:
    dest = OUT / row["path"]
    if dest.exists() and dest.stat().st_size > 100_000:
        return f"skip {row['path']}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"{RESOLVE}/{row['path']}",
                                 headers={"User-Agent": "ai-mechanic"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            break
        except Exception:
            if attempt == 4:
                raise
            import time; time.sleep(2 * (attempt + 1))
    dest.write_bytes(data)
    return f"ok {row['path']} {len(data)}"


if __name__ == "__main__":
    rows = select()
    print("selected", len(rows))
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, msg in enumerate(ex.map(fetch, rows), 1):
            if i % 100 == 0:
                print(i, msg)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "metadata.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done", len(rows), "->", OUT / "metadata.csv")
