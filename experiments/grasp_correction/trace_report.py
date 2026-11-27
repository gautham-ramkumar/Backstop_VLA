"""Summarise TRACE runs: where the learned correction disagrees with the truth.

python3 trace_report.py data/grasp_correction/trace
"""

import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
results = {
    r["episode_index"]: r
    for r in map(json.loads, (root / "results.jsonl").read_text().splitlines())
}
print(
    "ep  task ok | nudged | pred err cm (median, 90th) | xy direction agree"
    " | true xy err at close cm | bowl moved before close cm"
)
for f in sorted(root.glob("trace_ep*.npy")):
    t = np.load(f)
    ep = int(f.stem[-3:])
    gap, true, pred, delta, bowl = (
        t[:, 1],
        t[:, 2:5] * 100,
        t[:, 5:8] * 100,
        t[:, 8:11],
        t[:, 14:17],
    )
    nudged = np.abs(delta).sum(1) > 0
    err = np.linalg.norm(pred[nudged] - true[nudged], axis=1)
    cos = np.sum(pred[nudged, :2] * true[nudged, :2], 1) / (
        np.linalg.norm(pred[nudged, :2], axis=1) * np.linalg.norm(true[nudged, :2], axis=1) + 1e-9
    )
    closed = np.flatnonzero(gap < 0.06)
    c = closed[0] if len(closed) else len(t) - 1
    moved = np.linalg.norm(bowl[c] - bowl[0]) * 100
    r = results[ep]
    print(
        f"{ep:3d} {r['task_id']:4d} {str(r['success']):5s} | {nudged.sum():6d} | "
        f"{np.median(err):5.2f} {np.percentile(err, 90):5.2f} | {np.mean(cos > 0.5):6.0%} | "
        f"{np.linalg.norm(true[c, :2]):5.2f} (step {int(t[c, 0])}) | {moved:5.2f}"
    )
