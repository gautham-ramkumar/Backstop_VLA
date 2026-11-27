"""Approach frames with the oracle correction as their label.

Input per frame: both camera images (96x96), the 8-D robot state and the task id,
all things a real robot has. Label: bowl + good grasp offset - hand (cm), from the
saved sim state; used only as a training target, never as an input.

    uv run python build_probe_data.py OUT.npz shard [shard ...]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from backstop.corpus.layout import ShardLayout
from backstop.corpus.privileged import load_sim_state

sys.path.insert(0, str(Path(__file__).parent))
from oracle_nudge import BOWL, FINGERS, GOOD_OFFSET_CM  # noqa: E402

SIZE = 96
# Training window (xy distance). The first corrector used 0.20 m and misfired from farther
# out, where it had never seen a frame; WINDOW_M=9 keeps the whole open-gripper approach.
NEAR_M = float(os.environ.get("WINDOW_M", "0.20"))
RAW = 360
DATASET = {"clean": "backstop_spatial_clean_k4"}


def frames(video: Path):
    """Every frame of a concatenated shard video, resized, in file order."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = RAW * RAW * 3
    while True:
        buf = proc.stdout.read(n)
        if len(buf) < n:
            break
        img = np.frombuffer(buf, np.uint8).reshape(RAW, RAW, 3)
        yield cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    proc.wait()


def shard_rows(layout: ShardLayout, shard: str):
    root = Path("data/lerobot") / DATASET.get(shard, f"backstop_spatial_{shard}_k4")
    episodes = {
        e["episode_index"]: e
        for e in json.loads((layout.run_stem(layout.eval_root, shard) / "eval.json").read_text())[
            "episodes"
        ]
    }
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    t = pa.concat_tables(
        [
            pq.read_table(f, columns=["index", "episode_index", "frame_index", "observation.state"])
            for f in files
        ]
    )
    order = np.argsort(np.asarray(t["index"]))
    ep = np.asarray(t["episode_index"])[order]
    fr = np.asarray(t["frame_index"])[order]
    st = np.stack(t["observation.state"].to_numpy(zero_copy_only=False))[order]
    videos = [
        sorted((root / "videos" / f"observation.images.{k}").glob("chunk-*/file-*.mp4"))
        for k in ("image", "image2")
    ]
    assert all(len(v) == 1 for v in videos), "expected one video file per camera"
    states = {}
    keep_img, keep = [], []
    for row, (a, b) in enumerate(zip(frames(videos[0][0]), frames(videos[1][0]), strict=False)):
        i, f = int(ep[row]), int(fr[row])
        if i not in states:
            states[i] = load_sim_state(layout.privileged_root, shard, i)
        sim = states[i][f]
        task = episodes[i]["task_id"]
        err = sim[BOWL] + np.array(GOOD_OFFSET_CM[task]) / 100 - st[row, :3]
        if sim[FINGERS[0]] - sim[FINGERS[1]] > 0.06 and np.linalg.norm(err[:2]) < NEAR_M:
            keep_img.append(np.concatenate([a, b], axis=-1))
            keep.append((st[row], task, err * 100, i, f, episodes[i]["success"]))
    print(
        f"{shard}: {row + 1} frames decoded (parquet has {len(ep)}), {len(keep)} approach frames",
        flush=True,
    )
    assert row + 1 == len(ep), "video and parquet frame counts differ"
    return keep_img, keep


def main() -> int:
    out, shards = Path(sys.argv[1]), sys.argv[2:]
    layout = ShardLayout()
    imgs, rows, names = [], [], []
    for shard in shards:
        a, b = shard_rows(layout, shard)
        imgs += a
        rows += b
        names += [shard] * len(b)
    np.savez_compressed(
        out,
        img=np.stack(imgs),
        state=np.stack([r[0] for r in rows]).astype(np.float32),
        task=np.array([r[1] for r in rows]),
        y=np.stack([r[2] for r in rows]).astype(np.float32),
        episode=np.array([r[3] for r in rows]),
        frame=np.array([r[4] for r in rows]),
        success=np.array([r[5] for r in rows]),
        shard=np.array(names),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
