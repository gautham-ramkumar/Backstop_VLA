# Rebuild the grasp-correction experiment end to end (about 5 h on an RTX 4070 laptop).
# Outputs go to data/grasp_correction_wide/ (gitignored). Each run step resumes if restarted.
# WINDOW_M=0.20 D=data/grasp_correction reproduces the first, final-approach-only corrector.
set -ex
cd "$(dirname "$0")/../.."
E=experiments/grasp_correction; D=${D:-data/grasp_correction_wide}
export WINDOW_M=${WINDOW_M:-9}  # training window in metres; 9 keeps the whole approach
run() { PYTHONPATH=$E MUJOCO_GL=egl uv run python "$@"; }
[ -f $D/probe_clean.npz ] || env -u PYTHONPATH uv run python $E/build_probe_data.py $D/probe_clean.npz clean
[ -f $D/probe_train.npz ] || env -u PYTHONPATH uv run python $E/build_probe_data.py $D/probe_train.npz lighting camera object_pose distractor action_noise
[ -f $D/probe_vision.pt ] || env -u PYTHONPATH uv run python $E/train_probe.py $D > $D/train.log 2>&1
DAGGER=1 LEARNED_WEIGHTS=$D/probe_vision.pt run $E/oracle_nudge.py $D/dagger > $D/dagger.log 2>&1
[ -f $D/probe_vision_dagger.pt ] || WITH_DAGGER=1 env -u PYTHONPATH uv run python $E/train_probe.py $D > $D/train_dagger.log 2>&1
SPOIL=1 LEARNED_WEIGHTS=$D/probe_vision_dagger.pt run $E/oracle_nudge.py $D/spoil > $D/spoil.log 2>&1
touch $D/spoil_done
run $E/oracle_nudge.py $D/nudge > $D/nudge.log 2>&1
LEARNED_WEIGHTS=$D/probe_vision_dagger.pt run $E/oracle_nudge.py $D/nudge_dagger > $D/nudge_dagger.log 2>&1
GATE=1 LEARNED_WEIGHTS=$D/probe_vision_dagger.pt run $E/oracle_nudge.py $D/gated > $D/gated.log 2>&1
FRAMES=1 LEARNED_WEIGHTS=$D/probe_vision_dagger.pt run $E/oracle_nudge.py $D/clip > $D/clip.log 2>&1
env -u PYTHONPATH uv run python $E/make_clip.py $D/clip 1 docs/assets
