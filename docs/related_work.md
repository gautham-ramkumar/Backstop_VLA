# Related work: detection that leads to recovery

**Checked 2026-11-23, from arXiv abstracts only** (full texts not read). The question
was whether anyone has combined a runtime failure detector with a recovery that
does not stop the robot. Short answer: both halves exist, and several papers
already join them. What still looks open is narrower; see the last section.

## Closest prior work

| Paper | Detector | What happens on an alarm | Setting |
|---|---|---|---|
| [Backtrack](https://arxiv.org/abs/2610.32941) (Landeg, Tambe, Oct 2026) | small head on the VLA's internal features | **pause**, retrace recent motion, hand back to the unchanged policy | **frozen SmolVLA**, π0.5, π0-FAST on LIBERO; MetaWorld. Failure rate −19–48% on LIBERO-Long, smaller on the short suites |
| [AEGIS](https://arxiv.org/abs/2606.06660) (Jun 2026) | probe on a weak policy's activations (early-window AUROC 0.764) | **switch to a stronger separate policy, only for flagged steps** (38% of steps) | LIBERO-Spatial; recovers 10.1% of lost trajectories vs 4.6% blind and 5.1% random-trigger; paired McNemar, pre-registered |
| [ReCoVLA](https://arxiv.org/abs/2606.09630) (Jun 2026) | external VLM infers the failure mode | dispatches a **residual recovery policy** trained in sim with a VLM-selected reward | frozen π0.5; sim 36.7% → 66.7%, real 61.7% |
| [Learned corrector vs simple retreat](https://arxiv.org/abs/2610.06921) (Oct 2026) | learned pipeline | correction vs **scripted retreat** vs **plain re-run placebo** | frozen π0.5 on **RoboTwin (bimanual)**; gain on 1 of 4 tasks; 43.2% of failures succeed on a plain re-run; a fixed-time retreat matched the learned pipeline |
| [GUARD](https://arxiv.org/abs/2611.10343) (Nov 2026) | dense anomaly score from the policy's training data | **continuous steering** of the denoising process through a learned Q-function; policy unchanged | diffusion / flow policies on Adroit dexterous tasks; sim-to-real |
| [RESCUE](https://arxiv.org/abs/2610.13516) (Oct 2026) | evaluates monitors, counterfactually | asks whether an alarm is early enough to act on | OpenVLA-OFT, π0.5 on LIBERO-Spatial / LIBERO-Plus; under stop-and-reset, even an ideal detector can afford only 2.0–3.3% false alarms |

Also relevant:
- [PLD](https://arxiv.org/abs/2511.00091): residual RL specialists on a frozen VLA, hybrid
  VLA → specialist rollouts at a chosen step, then distillation back into the VLA.
- [Uncertainty-aware residual RL](https://arxiv.org/abs/2506.17564) (Dodeja et al.): base-policy
  uncertainty focuses the residual's *exploration* during training (not a runtime gate).
- [ActProbe](https://arxiv.org/abs/2606.08508): early detection from action chunks alone
  (temporal consistency and magnitude); the same family as Backstop's disagreement signal.
- [FAIL-Detect](https://arxiv.org/abs/2503.08558), [SAFE](https://arxiv.org/abs/2506.09937),
  Sentinel: detection only.

## What this means for Backstop

- **Our recovery results agree with published work.** Fresh tries rescued 42% of failed
  scenes here; the RoboTwin study finds 43.2% on a plain re-run. A scripted retreat
  matching a learned corrector is their finding too. The placebo and retreat baselines
  are now expected, not optional.
- **"Detect, then recover" is no longer a gap.** Backtrack does it for frozen SmolVLA on
  LIBERO, our exact setting. AEGIS does selective per-step handoff without a full stop.
  ReCoVLA does detection plus residual recovery.

## What still looks open (from abstracts; needs a full-text check)

1. **Continuous blending of a residual correction into a frozen VLA, weighted by a
   failure score**, with no pause and no hard switch. AEGIS switches discretely to
   another policy; Backtrack pauses; ReCoVLA dispatches. GUARD steers continuously,
   but on diffusion policies for Adroit, not VLAs, and through denoising gradients
   rather than an additive residual.
   **Tested here (2026-11-26, [grasp correction](grasp_correction.md)):** weighting the
   correction by action-chunk disagreement made it worse (6 of 21 failures fixed vs 17
   ungated), because disagreement during the approach does not tell misses from good
   grasps. An ungated, bounded residual is what worked.
2. **Pause time and smoothness at handoff as reported metrics.** None of the abstracts
   above report them.
3. **Bimanual, without a freeze.** The one bimanual study (RoboTwin) found little gain
   from correction.

A claim of novelty has to be this narrow, and an experiment has to beat Backtrack
(retrace), AEGIS-style switching, a random-trigger placebo and a plain re-run, on
success *and* pause time.
