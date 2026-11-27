"""Feasibility test: can a small, bounded correction added to frozen SmolVLA's actions
rescue empty-grasp failures, without pausing the policy?

The default correction is an oracle (it reads the bowl's true position from the
simulator), so it is an upper bound on what a learned residual could do. With
LEARNED_WEIGHTS set, a camera-trained network replaces the oracle.
Each run restores its recorded start scene; a restored start is not bit-identical to
the recording, so every corrected run is compared against a no-correction control.

    E=experiments/grasp_correction; D=data/grasp_correction
    PYTHONPATH=$E MUJOCO_GL=egl uv run python $E/oracle_nudge.py $D/nudge   # oracle + controls
    LEARNED_WEIGHTS=$D/probe_vision.pt ... $D/nudge_learned                 # learned, test set
    DAGGER=1 LEARNED_WEIGHTS=$D/probe_vision.pt ... $D/dagger               # collect DAgger frames
    SPOIL=1 LEARNED_WEIGHTS=$D/probe_vision_dagger.pt ... $D/spoil          # unused successes
    GATE=1 LEARNED_WEIGHTS=$D/probe_vision_dagger.pt ... $D/gated           # disagreement-gated
    TRACE=1,9 LEARNED_WEIGHTS=... $D/trace                                  # per-step traces
    FRAMES=1 LEARNED_WEIGHTS=... $D/clip           # camera frames, with and without correction
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from backstop.config import PipelineConfig
from backstop.corpus.layout import ShardLayout
from backstop.corpus.privileged import load_sim_state
from backstop.env.libero import (
    close_libero,
    max_episode_steps,
    restore_observation,
    sim_state,
    task_description,
)
from backstop.eval.pipeline import build_runtime
from backstop.record.loop import read_success
from backstop.record.obs import ObsPipeline
from backstop.record.step import Decider
from backstop.record.timing import StageTimer

# Hand minus bowl at the moment successful runs close the gripper (cm), per task,
# measured from the clean shard's successes.
GOOD_OFFSET_CM = {
    0: (-0.5, -6.2, 3.0),
    1: (0.1, 3.6, 2.8),
    2: (-0.4, 3.1, 3.6),
    3: (-1.1, 2.6, 3.4),
    4: (-3.5, 4.0, 3.2),
    5: (-0.5, -3.9, 1.9),
    6: (-1.2, 5.9, 1.9),
    7: (-1.6, 4.6, 1.9),
    8: (-2.0, -5.0, 1.8),
    9: (-3.3, 5.3, 1.3),
}
BOWL = slice(10, 13)  # akita_black_bowl_1 in the 92-wide sim state (always the target)
FINGERS = (8, 9)
METRES_PER_UNIT = 0.05  # OSC position scale: one action unit moves the hand up to 5 cm
GAIN = 0.5  # close half the remaining error each step
NEAR_M = 0.15  # only nudge on the final approach
MAX_STEPS = 200  # good clean runs finish by about step 130
EMPTY_GRASPS = [1, 14, 17, 29, 32, 34, 36, 37, 38, 49, 72, 73, 78, 79, 84, 91, 92, 93, 96, 97, 98]
SUCCESSES = [0, 10, 30, 51, 70, 90]  # one success from each of several tasks


def nudge(state: np.ndarray, sim: np.ndarray, task_id: int, eps: float) -> np.ndarray:
    """Bounded xyz correction toward the good grasp pose, or zeros outside the approach."""
    out = np.zeros(3)
    gripper_open = sim[FINGERS[0]] - sim[FINGERS[1]] > 0.06
    target = sim[BOWL] + np.array(GOOD_OFFSET_CM[task_id]) / 100
    err = target - state[:3]
    if eps > 0 and gripper_open and np.linalg.norm(err[:2]) < NEAR_M:
        out = np.clip(GAIN * err / METRES_PER_UNIT, -eps, eps)
    return out


class LearnedNudge:
    """The same bounded correction, from a vision network instead of the sim.

    Inputs are only what a real robot has: both cameras, the 8-D state (its finger
    opening says whether the gripper is open) and the task id.
    """

    def __init__(self, weights: Path) -> None:
        import torch  # noqa: PLC0415
        from train_probe import Probe  # noqa: PLC0415

        self.torch = torch
        self.model = Probe(vision=True).to("cuda")
        self.model.load_state_dict(torch.load(weights, map_location="cuda"))
        self.model.eval()

    def __call__(self, frame_obs: dict, state: np.ndarray, task_id: int, eps: float) -> np.ndarray:
        if eps <= 0 or state[6] - state[7] <= 0.06:  # gripper closed: leave the policy alone
            return np.zeros(3)
        img = small_images(frame_obs)
        t = self.torch
        with t.no_grad():
            err_cm = (
                self.model(
                    t.from_numpy(img[None]).cuda(),
                    t.from_numpy(state[None].astype(np.float32)).cuda(),
                    t.tensor([task_id]).cuda(),
                )[0]
                .cpu()
                .numpy()
            )
        err = err_cm.astype(np.float64) / 100
        self.last_pred = err
        if np.linalg.norm(err[:2]) >= NEAR_M:
            return np.zeros(3)
        return np.clip(GAIN * err / METRES_PER_UNIT, -eps, eps)


LEARNED: LearnedNudge | None = None
RECORD: list | None = None  # DAgger: frames the learned nudge visits, with the oracle's label
# Disagreement gate (GATE=1): correction x w, w = clip((max of the last 10 steps'
# disagreement - LO) / (HI - LO), 0, 1). LO/HI are the 50th/95th percentiles of that
# score on approach frames of successful *perturbed-shard* runs, and the 10-step max
# was chosen there, over instant / EMA / 5-step max, before any gated run.
GATE_LO, GATE_HI, GATE_WINDOW = 0.103, 0.145, 10
GATE = bool(os.environ.get("GATE"))
TRACE: list | None = None  # diagnosis: step, finger gap, true err, predicted err, delta, hand, bowl
FRAMES: list | None = None  # agentview frames for a clip (FRAMES=ids)


def small_images(frame_obs: dict) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return np.concatenate(
        [
            cv2.resize(np.asarray(frame_obs[k]), (96, 96), interpolation=cv2.INTER_AREA)
            for k in ("image", "image2")
        ],
        axis=-1,
    )


def run(runtime, obs, decide, ep, eps: float) -> dict:
    from lerobot.envs.utils import NEW_ROLLOUT_OPTION  # noqa: PLC0415

    vec_env = runtime.envs[ep["suite"]][ep["task_id"]]
    decide.policy.reset()
    vec_env.reset(seed=[ep["seed"]], options={NEW_ROLLOUT_OPTION: True})
    # Reset by seed alone does not rebuild the recorded scene; restore its saved start.
    start = load_sim_state(ShardLayout().privileged_root, "clean", ep["episode_index"])
    raw = restore_observation(vec_env, start[0])
    task = task_description(vec_env, fallback=ep["suite"])
    success, done, step, nudged, size = False, False, 0, 0, 0.0
    scores, weights = [], []
    while not done and step < min(MAX_STEPS, max_episode_steps(vec_env)):
        prepared = obs.prepare(raw, task)
        if FRAMES is not None:
            FRAMES.append(np.asarray(prepared.frame_obs["image"]).copy())
        state = np.asarray(prepared.frame_obs["state"], dtype=np.float64)
        decision = decide(
            obs.normalize(prepared), episode_seed=ep["seed"], step=step, perturb=lambda a: a
        )
        action = np.array(decision.action, dtype=np.float32, copy=True)
        if RECORD is not None:
            sim = np.asarray(sim_state(vec_env))
            err = sim[BOWL] + np.array(GOOD_OFFSET_CM[ep["task_id"]]) / 100 - state[:3]
            if sim[FINGERS[0]] - sim[FINGERS[1]] > 0.06 and np.linalg.norm(err[:2]) < float(
                os.environ.get("WINDOW_M", "0.20")
            ):
                RECORD.append(
                    (
                        small_images(prepared.frame_obs),
                        state.astype(np.float32),
                        ep["task_id"],
                        (err * 100).astype(np.float32),
                        ep["episode_index"],
                    )
                )
        if LEARNED is not None:
            LEARNED.last_pred = np.full(3, np.nan)
            delta = LEARNED(prepared.frame_obs, state, ep["task_id"], eps)
            if TRACE is not None:  # what the network saw vs the truth, every step
                sim = np.asarray(sim_state(vec_env))
                TRACE.append(
                    np.concatenate(
                        [
                            [step, sim[FINGERS[0]] - sim[FINGERS[1]]],
                            sim[BOWL] + np.array(GOOD_OFFSET_CM[ep["task_id"]]) / 100 - state[:3],
                            LEARNED.last_pred,
                            delta,
                            state[:3],
                            sim[BOWL],
                        ]
                    )
                )
        else:
            delta = nudge(state, np.asarray(sim_state(vec_env)), ep["task_id"], eps)
        if GATE:
            from backstop.guard.online import step_disagreement  # noqa: PLC0415

            scores.append(step_disagreement(decision.samples))
            w = float(np.clip((max(scores[-GATE_WINDOW:]) - GATE_LO) / (GATE_HI - GATE_LO), 0, 1))
            if delta.any():
                weights.append(w)
            delta = delta * w
        if delta.any():
            nudged += 1
            size += float(np.abs(delta).max())
        action[0, :3] += delta
        raw, _r, terminated, truncated, info = vec_env.step(action)
        success = read_success(info, success)
        done = bool(terminated[0] or truncated[0])
        step += 1
    return {
        "episode_index": ep["episode_index"],
        "task_id": ep["task_id"],
        "eps": eps,
        "recorded_success": ep["success"],
        "success": success,
        "n_steps": step,
        "nudged_steps": nudged,
        "mean_nudge": size / nudged if nudged else 0.0,
        **({"mean_gate": float(np.mean(weights)) if weights else 0.0} if GATE else {}),
    }


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig.from_yaml(Path("configs/record/spatial_clean_k4.yaml"))
    cfg.record.enabled = False
    k = 4 if GATE else 1  # the gate needs the guard's K=4 samples; the executed action is unchanged
    cfg.record.k_samples = k
    layout = ShardLayout()
    episodes = {
        e["episode_index"]: e
        for e in json.loads((layout.run_stem(layout.eval_root, "clean") / "eval.json").read_text())[
            "episodes"
        ]
    }
    runtime = build_runtime(cfg)
    obs = ObsPipeline(runtime.processors)
    decide = Decider(runtime.policy, runtime.processors, k, StageTimer())
    saved = out / "results.jsonl"
    done = (
        {(r["episode_index"], r["eps"]) for r in map(json.loads, saved.read_text().splitlines())}
        if saved.exists()
        else set()
    )
    try:
        # Each corrected run gets a no-correction control through this same pipeline.
        plan = [(i, e) for i in EMPTY_GRASPS + SUCCESSES for e in (0.0, 0.3)]
        if os.environ.get("LEARNED_WEIGHTS"):  # controls already ran; only the nudged runs
            global LEARNED
            LEARNED = LearnedNudge(Path(os.environ["LEARNED_WEIGHTS"]))
            plan = [(i, 0.3) for i in EMPTY_GRASPS + SUCCESSES]
        if os.environ.get("DAGGER"):  # collect on clean episodes outside the test set
            global RECORD
            RECORD = []
            test = set(EMPTY_GRASPS + SUCCESSES)
            pick = []
            for t in range(10):
                pick += [
                    i for i, e in sorted(episodes.items()) if e["task_id"] == t and i not in test
                ][:3]
            plan = [(i, 0.3) for i in pick]
        if os.environ.get("SPOIL"):  # recorded successes unused so far, each with its own control
            dagger_eps = {int(p.stem[-3:]) for p in (out.parent / "dagger").glob("dagger_ep*.npz")}
            used = set(EMPTY_GRASPS + SUCCESSES) | dagger_eps
            plan = [
                (i, e)
                for i, ep in sorted(episodes.items())
                if ep["success"] and i not in used
                for e in (0.0, 0.3)
            ]
        if GATE:  # failure test, then the unused good runs; controls come from the ungated runs
            dagger_eps = {int(p.stem[-3:]) for p in (out.parent / "dagger").glob("dagger_ep*.npz")}
            used = set(EMPTY_GRASPS + SUCCESSES) | dagger_eps
            plan = [(i, 0.3) for i in EMPTY_GRASPS + SUCCESSES]
            plan += [
                (i, 0.3) for i, ep in sorted(episodes.items()) if ep["success"] and i not in used
            ]
        if os.environ.get("TRACE"):  # e.g. TRACE=70,90,92: log every step of these runs
            global TRACE
            TRACE = []
            plan = [(int(i), 0.3) for i in os.environ["TRACE"].split(",")]
        if os.environ.get("FRAMES"):  # e.g. FRAMES=1: each run with and without the correction
            global FRAMES
            FRAMES = []
            plan = [(int(i), e) for i in os.environ["FRAMES"].split(",") for e in (0.0, 0.3)]
        if len(sys.argv) > 2:
            plan = plan[: int(sys.argv[2])]
        for index, eps in plan:
            if (index, eps) in done:
                continue
            if RECORD is not None:
                RECORD.clear()
            if TRACE is not None:
                TRACE.clear()
            if FRAMES is not None:
                FRAMES.clear()
            row = run(runtime, obs, decide, episodes[index], eps)
            if FRAMES:
                np.save(out / f"frames_ep{index:03d}_eps{eps}.npy", np.stack(FRAMES))
            if TRACE:
                np.save(out / f"trace_ep{index:03d}.npy", np.stack(TRACE))
            if RECORD:
                np.savez_compressed(
                    out / f"dagger_ep{index:03d}.npz",
                    img=np.stack([r[0] for r in RECORD]),
                    state=np.stack([r[1] for r in RECORD]),
                    task=np.array([r[2] for r in RECORD]),
                    y=np.stack([r[3] for r in RECORD]),
                    episode=np.array([r[4] for r in RECORD]),
                )
                row["recorded_frames"] = len(RECORD)
            with saved.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    finally:
        close_libero(runtime.envs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
