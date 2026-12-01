#!/usr/bin/env python3
"""
Turn the IMS bearing Set 2 snapshots into the files this example uploads.

Usage:
    python 1_prepare_data/prepare_bearing.py [--input DIR]   # DIR holds the 984 Set 2 files
                                                             # (default: data/raw/ims/2nd_test)

Set 2 is one run to failure: 984 snapshots of 20,480 samples (about 1 s at 20 kHz),
one every 10 minutes, until bearing 1's outer race failed. Each snapshot is its own
recording, so windows never join two snapshots: each head file holds one snapshot,
and the scorer skips windows that cross snapshots.

Labels. Bearing 1's RMS is steady in the first days. A snapshot is `degraded` from the
first one where that RMS stays above the healthy band (mean + 3 sd of snapshots
1-400) for 10 snapshots in a row: snapshot 533, 2004-02-16 03:12. Before it, `healthy`.

Roles. The run is cut into blocks of 10 snapshots (100 minutes), assigned in turn:
    block % 4 == 0   head      snapshots 1-7 head training, 8-9 head validation,
                               10 n-shot (first 2,048 rows of each)
    block % 4 == 2   validation  first 2,048 rows of each snapshot (for choosing the head)
    block % 4 in 1,3 test      scored in the full run
so every role covers the whole life of the bearing.

Writes (z-scored with the mean and std of the healthy head-training snapshots):
    data/head/bearing_head_{train,val}_{healthy,degraded}_s<snapshot>.csv
    data/bearing_healthy.csv, data/bearing_degraded.csv   n-shot files
    data/bearing_{quick_test,validation,test}.csv         what the batch jobs classify
    data/bearing_{quick_test,validation,test}_truth.csv   one row per snapshot piece:
        snapshot, first row, rows, first timestamp, label, role (for 5_evaluate)
    data/bearing_zscore_stats.json

Timestamps are microseconds since the first snapshot: the snapshot's start time from its
file name, plus 50 us per sample.
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atai  # noqa: E402

N_SNAPSHOTS, SNAPSHOT_ROWS = 984, 20480
SAMPLE_US = 50
BASELINE, ONSET_RUN = 400, 10  # healthy band from snapshots 1-400; 10 in a row above it
BLOCK = 10
HEAD_ROWS = NSHOT_ROWS = QUICK_ROWS = 2048  # two windows of 1024
QUICK_SNAPSHOTS = (295, 800)


def role(snapshot: int) -> str:
    block, pos = divmod(snapshot - 1, BLOCK)
    if block % 4 == 2:
        return "validation"
    if block % 4 in (1, 3):
        return "test"
    return "head_train" if pos < 7 else "head_val" if pos < 9 else "nshot"


def read_snapshot(path: str) -> list:
    rows = [[float(v) for v in line.split()] for line in open(path)]
    if len(rows) != SNAPSHOT_ROWS or any(len(r) != len(atai.CHANNELS) for r in rows):
        sys.exit(f"{path}: expected {SNAPSHOT_ROWS} rows of {len(atai.CHANNELS)} values")
    return rows


def find_onset(rms: list) -> int:
    base = rms[:BASELINE]
    m = sum(base) / len(base)
    sd = math.sqrt(sum((x - m) ** 2 for x in base) / len(base))
    for i in range(len(rms) - ONSET_RUN + 1):
        if all(x > m + 3 * sd for x in rms[i:i + ONSET_RUN]):
            print(f"  bearing 1 RMS healthy band {m:.4f} +- {3 * sd:.4f} g; onset at snapshot {i + 1}")
            return i + 1
    sys.exit("No degradation onset found in bearing 1's RMS")


class Writer:
    """A z-scored CSV of timestamp + channels; optionally a truth CSV of its pieces."""

    def __init__(self, path, means, stds, truth=False):
        self.means, self.stds, self.rows, self.path = means, stds, 0, path
        self.f = open(path, "w")
        self.f.write(",".join([atai.TIMESTAMP] + atai.CHANNELS) + "\n")
        self.t = None
        if truth:
            self.t = open(path.replace(".csv", "_truth.csv"), "w")
            self.t.write("snapshot,first_row,rows,first_timestamp,label,role\n")

    def write(self, start_us, rows, snapshot=None, lab=None, rol=None):
        if self.t:
            self.t.write(f"{snapshot},{self.rows},{len(rows)},{start_us},{lab},{rol}\n")
        for j, v in enumerate(rows):
            z = ",".join(f"{(x - m) / sd:.5f}" for x, m, sd in zip(v, self.means, self.stds))
            self.f.write(f"{start_us + j * SAMPLE_US},{z}\n")
        self.rows += len(rows)

    def close(self, quiet=False):
        self.f.close()
        if self.t:
            self.t.close()
        if not quiet:
            print(f"  {os.path.relpath(self.path)}: {self.rows:,} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare the IMS bearing Set 2 files for upload.")
    ap.add_argument("--input", default=str(atai.DATA_DIR / "raw" / "ims" / "2nd_test"),
                    help="folder with the 984 Set 2 snapshot files")
    args = ap.parse_args()
    src = os.path.expanduser(args.input)
    if not os.path.isdir(src):
        sys.exit(f"Missing {src}. Download and extract the IMS data first (see README).")
    names = sorted(n for n in os.listdir(src) if not n.startswith("."))
    if len(names) != N_SNAPSHOTS:
        sys.exit(f"{src}: {len(names)} files, expected {N_SNAPSHOTS}")
    t0 = datetime.strptime(names[0], "%Y.%m.%d.%H.%M.%S")
    start_us = [int((datetime.strptime(n, "%Y.%m.%d.%H.%M.%S") - t0).total_seconds()) * 1_000_000 for n in names]
    paths = [os.path.join(src, n) for n in names]

    print("Pass 1: bearing 1 RMS and z-score stats")
    t = time.time()
    rms = []
    for p in paths:
        b1 = [r[0] for r in read_snapshot(p)]
        mean1 = sum(b1) / len(b1)
        rms.append(math.sqrt(sum((x - mean1) ** 2 for x in b1) / len(b1)))
    onset = find_onset(rms)
    n, s, ss = 0, [0.0] * 4, [0.0] * 4
    for i, p in enumerate(paths, 1):
        if role(i) == "head_train" and i < onset:
            for r in read_snapshot(p):
                n += 1
                for c, x in enumerate(r):
                    s[c] += x
                    ss[c] += x * x
    means = [a / n for a in s]
    stds = [math.sqrt(b / n - m * m) for b, m in zip(ss, means)]
    with open(atai.DATA_DIR / "bearing_zscore_stats.json", "w") as f:
        json.dump({"source": "healthy head-training snapshots", "n_rows": n, "onset_snapshot": onset,
                   "channels": atai.CHANNELS, "mean": means, "std": stds}, f, indent=1)
    print(f"  z-score stats from {n:,} rows ({time.time() - t:.0f} s)")

    def label(i):
        return "healthy" if i < onset else "degraded"

    print("Pass 2: writing files")
    t = time.time()
    atai.HEAD_DIR.mkdir(parents=True, exist_ok=True)
    for old in atai.HEAD_DIR.glob("bearing_head_*.csv"):
        old.unlink()
    nshot = {c: Writer(str(atai.DATA_DIR / atai.NSHOT_FILES[c]), means, stds) for c in atai.CLASSES}
    val = Writer(str(atai.DATA_DIR / "bearing_validation.csv"), means, stds, truth=True)
    quick = Writer(str(atai.DATA_DIR / "bearing_quick_test.csv"), means, stds, truth=True)
    test = Writer(str(atai.DATA_DIR / "bearing_test.csv"), means, stds, truth=True)
    head_counts: dict = {}
    for i, p in enumerate(paths, 1):
        rows, r, lab, ts = read_snapshot(p), role(i), label(i), start_us[i - 1]
        test.write(ts, rows, i, lab, r)
        if r in ("head_train", "head_val"):
            split = r.split("_")[1]
            w = Writer(str(atai.HEAD_DIR / f"bearing_head_{split}_{lab}_s{i:03d}.csv"), means, stds)
            w.write(ts, rows[:HEAD_ROWS])
            w.close(quiet=True)
            head_counts[(split, lab)] = head_counts.get((split, lab), 0) + 1
        elif r == "nshot":
            nshot[lab].write(ts, rows[:NSHOT_ROWS])
        elif r == "validation":
            val.write(ts, rows[:HEAD_ROWS], i, lab, r)
        if i in QUICK_SNAPSHOTS:
            if r != "test":
                sys.exit(f"Quick-test snapshot {i} is in the {r} role")
            quick.write(ts, rows[:QUICK_ROWS], i, lab, r)
    for split in ("train", "val"):
        print(f"  head {split}: " + ", ".join(f"{head_counts.get((split, c), 0)} {c}" for c in atai.CLASSES)
              + f" snapshots x {HEAD_ROWS:,} rows")
    for w in (*nshot.values(), val, quick, test):
        w.close()
    print(f"  ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
