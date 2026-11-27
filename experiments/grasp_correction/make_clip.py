"""Side-by-side clip: the same restored scene with and without the grasp correction.

Reads frames saved by `FRAMES=1 ... oracle_nudge.py DIR` and writes an MP4 (20 Hz) and a GIF.
Both runs play together until the corrected one succeeds; that frame is held, then the
uncorrected run plays on at 3x to its 200-step cap.

    uv run python experiments/grasp_correction/make_clip.py DIR 1 docs/assets
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

FPS = 20
HOLD_S = 1.5
HEADER = 56
GREEN, RED, INK = (39, 174, 96), (192, 57, 43), (34, 34, 34)


def panel(frame: np.ndarray, title: str, note: str, color) -> np.ndarray:
    out = np.full((HEADER + frame.shape[0], frame.shape[1], 3), 255, np.uint8)
    out[HEADER:] = frame
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, title, (10, 22), font, 0.6, INK, 2, cv2.LINE_AA)
    cv2.putText(out, note, (10, 46), font, 0.5, color, 1, cv2.LINE_AA)
    return out


def encode(frames: list[np.ndarray], path: Path) -> None:
    h, w = frames[0].shape[:2]
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart",
        str(path),
    ]  # fmt: skip
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


def main() -> int:
    root, ep, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    rows = {r["eps"]: r for r in map(json.loads, (root / "results.jsonl").read_text().splitlines())
            if r["episode_index"] == ep}  # fmt: skip
    plain = np.load(root / f"frames_ep{ep:03d}_eps0.0.npy")
    fixed = np.load(root / f"frames_ep{ep:03d}_eps0.3.npy")
    assert not rows[0.0]["success"] and rows[0.3]["success"], "expected a rescued episode"
    n = len(fixed)
    gap = np.full((plain.shape[1] + HEADER, 8, 3), 255, np.uint8)

    def frame(t_plain: int, t_fixed: int) -> np.ndarray:
        done_fixed = t_fixed >= n - 1
        left = panel(plain[t_plain], "Frozen SmolVLA alone",
                     f"step {t_plain}" if t_plain < len(plain) - 1
                     else f"still no grasp at step {len(plain)} (test cap)",
                     RED if t_plain >= len(plain) - 1 else INK)  # fmt: skip
        right = panel(fixed[t_fixed], "+ learned grasp correction",
                      f"success at step {n} ({n / FPS:.1f} s)" if done_fixed else f"step {t_fixed}",
                      GREEN if done_fixed else INK)  # fmt: skip
        return np.concatenate([left, gap, right], axis=1)

    frames = [frame(t, t) for t in range(n)]
    frames += [frames[-1]] * int(HOLD_S * FPS)
    frames += [frame(t, n - 1) for t in range(n, len(plain), 3)]
    frames += [frame(len(plain) - 1, n - 1)] * int(HOLD_S * FPS)
    out.mkdir(parents=True, exist_ok=True)
    mp4 = out / f"grasp_fix_ep{ep:03d}.mp4"
    encode(frames, mp4)
    cv2.imwrite(str(mp4.with_suffix(".jpg")), cv2.cvtColor(frames[n - 1], cv2.COLOR_RGB2BGR))
    palette = "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse"
    gif = mp4.with_suffix(".gif")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(mp4),
                    "-vf", palette, str(gif)], check=True)  # fmt: skip
    for p in (mp4, gif, mp4.with_suffix(".jpg")):
        print(f"{p}  {p.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
