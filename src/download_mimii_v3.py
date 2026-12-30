"""Download the expanded paper-v3 MIMII subset from official Zenodo.

Source: DCASE 2020 Challenge Task 2 Development Dataset (Zenodo
3678171, doi:10.5281/zenodo.3678171), derived from MIMII (Zenodo
3384388, CC BY-SA 4.0). Per-machine zips are 1.0-1.4 GB, but only a
deterministic subset is needed, so this script reads each zip's
central directory with HTTP range requests and downloads only the
contiguous byte blocks containing selected clips (entries are stored
sorted by name, so first-N selections form contiguous runs). Every
extracted file is verified against the central directory CRC32 and
size. Files already present from v2 are reused and break download
runs, so rerunning is cheap.

V3 expands v2 (fan+pump, ids 00/02) to all four MIMII-derived machine
types and all four machine ids: fan, pump, slider, valve x 00/02/04/06
(16 machine-ids). Deterministic first-N by filename, no cherry-picking:
train normal 200/id (150 train + 50 validation split later),
test normal 50/id, test anomaly 50/id. Total 4800 clips.
Metadata goes to data_mimii/metadata_v3.csv so the v2 protocol stays
reproducible.
"""
from __future__ import annotations

import csv
import json
import re
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from download_mimii import OUT, PAT  # noqa: E402

MACHINES = ["fan", "pump", "slider", "valve"]
IDS = ["00", "02", "04", "06"]
CAPS = {("train", "normal"): 200, ("test", "normal"): 50,
        ("test", "anomaly"): 50}
ZENODO_API = "https://zenodo.org/api/records/3678171"
UA = {"User-Agent": "ai-mechanic"}


def fetch_range(url: str, start: int, end: int) -> bytes:
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                if r.status != 206:
                    raise RuntimeError(
                        f"range request failed: {r.status} {url}")
                data = r.read()
            if len(data) != end - start + 1:
                raise RuntimeError(
                    f"short range read: {len(data)} != {end - start + 1}")
            return data
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(60, 2 ** attempt))


def zip_entries(url: str, size: int) -> list[dict]:
    """Parse a remote zip's central directory via range requests."""
    tail = fetch_range(url, max(0, size - 65_558), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError(f"no end-of-central-directory in {url}")
    _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack(
        "<IHHHHIIH", tail[i:i + 22])
    cd = fetch_range(url, cd_off, cd_off + cd_size - 1)
    entries, pos = [], 0
    while pos < len(cd):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            raise RuntimeError("corrupt central directory")
        f = struct.unpack("<IHHHHHHIIIHHHHHII", cd[pos:pos + 46])
        method, crc, comp, uncomp = f[4], f[7], f[8], f[9]
        nlen, elen, comlen, lho = f[10], f[11], f[12], f[16]
        name = cd[pos + 46:pos + 46 + nlen].decode()
        entries.append({"name": name, "method": method, "crc": crc,
                        "comp": comp, "uncomp": uncomp, "lho": lho})
        pos += 46 + nlen + elen + comlen
    if len(entries) != n_total:
        raise RuntimeError(f"{url}: {len(entries)} entries != {n_total}")
    for e, nxt in zip(entries, entries[1:] + [{"lho": cd_off}]):
        e["end"] = nxt["lho"]  # local header + data span end
    return entries


def select(machine: str, entries: list[dict]) -> list[dict]:
    """First-N selection, in zip (sorted-name) order."""
    counts: dict[tuple, int] = {}
    rows = []
    for e in entries:
        m = re.search(r"/(train|test)/" + PAT.pattern, e["name"])
        if not m:
            continue
        split, label, mid = m.group(1), m.group(2), m.group(3)
        if mid not in IDS:
            continue
        key = (split, label, mid)
        if counts.get(key, 0) >= CAPS[(split, label)]:
            continue
        counts[key] = counts.get(key, 0) + 1
        rows.append({"path": e["name"], "machine": machine, "split": split,
                     "label": 0 if label == "normal" else 1,
                     "machine_id": mid, "entry": e})
    print(machine, {k: v for k, v in sorted(counts.items())}, flush=True)
    return rows


def download_block(job: tuple) -> int:
    """Download one contiguous run of missing entries and extract it."""
    url, run = job
    start, end = run[0]["entry"]["lho"], run[-1]["entry"]["end"] - 1
    blob = fetch_range(url, start, end)
    for row in run:
        e = row["entry"]
        off = e["lho"] - start
        if blob[off:off + 4] != b"PK\x03\x04":
            raise RuntimeError(f"bad local header for {e['name']}")
        nlen, elen = struct.unpack("<HH", blob[off + 26:off + 30])
        data_off = off + 30 + nlen + elen
        comp = blob[data_off:data_off + e["comp"]]
        if e["method"] == 8:
            data = zlib.decompress(comp, wbits=-15)
        elif e["method"] == 0:
            data = comp
        else:
            raise RuntimeError(f"unsupported method {e['method']}")
        if len(data) != e["uncomp"] or zlib.crc32(data) != e["crc"]:
            raise RuntimeError(f"CRC/size mismatch for {e['name']}")
        dest = OUT / row["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return len(run)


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
        # Runs of selected entries that are adjacent in the zip and
        # whose file is missing. Adjacency matters: selected clips for
        # different ids are separated by unselected clips, and merging
        # across them would download most of the zip.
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
    total_bytes = sum(r[-1]["entry"]["end"] - r[0]["entry"]["lho"]
                      for _, r in jobs)
    print(f"selected {len(all_rows)}, download blocks {len(jobs)}, "
          f"compressed bytes to fetch {total_bytes / 1e6:.0f} MB",
          flush=True)

    fetched = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for n in ex.map(download_block, jobs):
            fetched += n
            print(f"extracted {fetched} clips", flush=True)

    missing = [r["path"] for r in all_rows
               if not (OUT / r["path"]).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} files still missing")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "metadata_v3.csv", "w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["path", "machine", "split", "label",
                            "machine_id"])
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    print(f"done {len(all_rows)} clips, fetched {fetched} new, "
          f"reused {len(all_rows) - fetched} -> {OUT}/metadata_v3.csv",
          flush=True)
