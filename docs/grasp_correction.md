# Grasp correction: design note

**Status: tested (2026-11-27).** A small learned correction is added to the frozen
policy's actions during the approach. It turns 17 of 21 empty-grasp failures into
successes; with no correction, 2 of the 21 succeed (McNemar p = 6e-5). The correction
never pauses the policy. It breaks about 1 good run in 7 (6 of 39). Traces show that
only about 2 of those 6 come from the grasp itself; the rest fail later, while placing.
Gating the correction on the guard's disagreement score made it worse, so the ungated
version is the result. Residual RL on the grasp is not justified by these numbers.

Code: `experiments/grasp_correction/`. Outputs are in `data/grasp_correction_wide/`,
which is git-ignored.

![grasp fix](assets/grasp_fix_ep001.gif)

*Episode 1, restored from the same start, without (left) and with (right) the learned
correction. [Video](assets/grasp_fix_ep001.mp4). Rendered by
`experiments/grasp_correction/make_clip.py` from `FRAMES=1` runs.*

## Why this exists

Recovery after the guard fires does not help ([recovery](recovery.md)): by then the arm
has often moved the bowl. Most failures on the clean shard are *empty grasps*. The
gripper closes a few centimetres beside the bowl, then the policy stalls. That suggests
fixing the miss while it happens, instead of after the stall.

## Method

Think of a driver with a lane-keeping assist. The driver (SmolVLA) still steers; the
assist adds a small, capped push towards the lane centre, and only on the stretch where
it matters.

- **Correction.** Each step, the position part of the action becomes

  $$a_{xyz} = a^{\text{VLA}}_{xyz} + \operatorname{clip}\!\left(\tfrac{0.5\,\hat e}{0.05},\ \pm 0.3\right)$$

  Here $\hat e$ is the predicted gap, in metres, from the hand to a good grasp point on
  the bowl. The gain of 0.5 closes half the gap per step. 0.05 m is one action unit. The
  push is capped at 0.3 units.
- **Active only while the gripper is open and the predicted xy gap is under 15 cm.**
  Rotation and the gripper command are never changed.
- **Target.** The bowl's position plus a per-task good-grasp offset. The offset is the
  median of the hand-to-bowl offsets at grasp time on successful runs.
- **Oracle.** Reads $e$ from the simulator. It is an upper bound, not a deployable
  system.
- **Learned probe.** A small CNN, about 1 MB, sees what a real robot has: both cameras at
  96×96, the 8-D robot state and the task id. It predicts $e$ in cm.
  - Training data: approach frames from the perturbed shards. The simulator state is used
    only to make the labels.
  - Then one round of DAgger. The corrector drives 30 clean episodes that are not in the
    test set (the first 3 of each task). The oracle labels the frames those runs visit,
    and they are added to training at 3× weight.
- **Training window.** The first version trained only on frames within 20 cm of the bowl,
  but at test time the correction switched on from 20–30 cm out. On task 9 that pushed
  the hand down early and shoved the bowl 8–12 cm. Training on the whole open-gripper
  approach (`WINDOW_M=9`) fixed this.
- **Paired controls.** Restoring a recorded start scene is not bit-identical to the
  recording: 7 of 39 recorded successes fail on replay with no correction. So every
  corrected run is compared with a no-correction run from the same restored scene, and
  significance is an exact McNemar test.

## Results

| | Test failures (21): succeed | Recorded successes (6) | Good runs (39): succeed |
|---|---:|---:|---:|
| No correction (control) | 2 | 5 | 32 |
| Oracle | 16 (p = 1e-4) | 6 | n/a |
| Learned, 20 cm window + DAgger | 12 (p = 0.006) | 4 | 37 |
| **Learned, whole approach + DAgger** | **17 (p = 6e-5)** | **6** | **33** |
| Whole approach, disagreement-gated | 6 (p = 0.3) | 3 | 35 |

- **Test set.** 21 empty-grasp failures and 6 successes from the clean shard.
- **Good runs.** 39 recorded successes that were used for neither training nor DAgger.
  The 6 test successes are counted separately.
- **Breakage, pooled over all 39 runs whose control succeeded.** 6/39 for the
  whole-approach corrector, Clopper–Pearson 95% interval 6–31%. 5/39 for the gated one.
- **Overall, all 66 runs.** 39 succeed with no correction and 56 with the whole-approach
  corrector: 23 rescued, 6 broken.

**Where the breakage comes from.** Six good runs broke under the whole-approach
corrector: 9, 44, 59, 63, 64 and 88. Per-step traces (`TRACE=…`, summarised by
`trace_report.py`) sort them as follows:
- Episode 44 is flaky: it fails on some replays even without correction.
- Episodes 59, 63 and 64 lifted the bowl and then failed while placing it, which is
  outside what the corrector touches.
- Episodes 9 and 88 are weak grasps: the gripper closed 3.3 cm and 1.7 cm off target.

So the corrector itself breaks about 2 good runs in 32.

**Why gating failed.** The gate scales the correction by how unsure the policy looks:

$$w = \operatorname{clip}\!\left(\frac{\max_{\text{last 10 steps}} d - 0.103}{0.145 - 0.103},\ 0,\ 1\right)$$

$d$ is the guard's action-chunk disagreement, computed with K = 4. 0.103 and 0.145 are
its median and 95th percentile on the approach frames of successful perturbed runs. The
idea was to correct hard when the policy is unsure and leave confident runs alone. But
during the approach, disagreement does not separate the runs that will miss from the
ones that won't:
- The mean gate weight was 0.25 on runs whose control failed and 0.31 on runs whose
  control succeeded.
- The per-step AUROC on approach frames is 0.56.

So the gate mostly just weakened the correction everywhere. Rescues fell from 15 to 6,
and breakage stayed about the same. Disagreement keeps its job as the stop signal, where
it is measured per episode ([evaluation](evaluation.md)). It is not used as a correction
weight.

## Caveats

- Simulation only, on one policy and one suite (LIBERO-Spatial). Only the bowl-grasp
  failure mode is covered.
- The probe's labels come from privileged sim state. On a real robot, labels would need
  a motion-capture or calibrated-camera setup.
- 21 test failures is a small set. The p-values are for paired success/failure flips,
  not for effect size.
- An earlier, pre-DAgger learned probe rescued 10 of 21 and broke 3 test runs
  (p = 0.09). Its outputs were lost in a scratch-directory wipe, so it is not in the
  table.

## Reproduce

`experiments/grasp_correction/rebuild.sh` runs the whole chain and resumes if
interrupted. It takes about 5 h on an RTX 4070 laptop GPU.

```bash
bash experiments/grasp_correction/rebuild.sh
```

The steps are: build the probe frames, train the probe, collect DAgger runs, retrain,
run the good-run test, run the oracle with its controls, run the learned test, then run
the gated test. `WINDOW_M=0.20 D=data/grasp_correction` reproduces the 20 cm-window
version.
