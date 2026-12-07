# Superseded task-4 rollouts (shared scene object)

These 80 rollouts of task 4 ("pick up the black bowl in the top drawer of the wooden cabinet and place it on the
plate") were the first run of the wording study. They are kept for transparency but are **not** used in the
analysis.

**Why they were replaced:** the first run reset one LIBERO environment object for all eight wordings of a start.
In task 4, every further reset of the same object moves the wooden cabinet and the flat stove by up to 1.3 cm.
These bodies have no joints, so LIBERO's saved initial state does not put them back. The analysis caught this:
within each task-4 start the eight wordings recorded different initial-image and simulator-state hashes. All
other tasks were bit-for-bit identical across wordings.

**Fix:** `run.py` now builds a fresh environment for every rollout, which always gives the same scene. Task 4 was
rerun with this code; the new results are in `../../results/`.
