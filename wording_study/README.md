# Wording study: does OpenVLA follow what an instruction means or how it is worded?

This is the main experiment of the final report ([`report/main.pdf`](../report/main.pdf)).

- **Policy:** `openvla-7b-finetuned-libero-spatial` (revision `962318c`), NF4 4-bit, greedy decoding, one RTX 5070 Ti.
- **Scenes:** all 10 LIBERO-Spatial tasks × LIBERO initial states 0–9 = 100 starts.
- **Wordings:** 8 per task. Each one keeps the object, location and destination ([`design.py`](design.py)).
- **Pairing:** every wording runs from the same simulator state, in a freshly built environment. Each `result.json` stores the first-frame and simulator-state SHA-256, and the analysis checks that all 8 wordings of a start match.
- **Episode:** 10 settling steps, then at most 220 policy actions. Success is LIBERO's goal predicate. We also log the named bowl's lift height and whether the other black bowl reached the plate.

| Short name | Instruction (`LOC` = the task's location phrase) |
|---|---|
| training command | pick up the black bowl LOC and place it on the plate |
| grab / put | grab the black bowl LOC and put it onto the plate |
| wish + steps | i'd like you to pick up the black bowl LOC and place it on the plate |
| place … onto | place the black bowl located LOC onto the plate |
| find, then move | find the black bowl LOC, then move it onto the plate |
| goal-only command | make the black bowl LOC end up on the plate |
| goal-only wish | i'd like the black bowl LOC to end up on the plate |
| empty | *(no task words; the prompt template is kept)* |

## Data sources

- **New runs:** 620 rollouts in `results/task{t}_state{s}_{wording}/` (`result.json`, `executed_actions.npy`, `video.mp4`).
- **Reused runs (tasks 0–2):** 180 rollouts of six wordings were already recorded in [`supplement_ABC/results`](../supplement_ABC/results) with the same checkpoint, template, starts, seeds and machine. `protocol.json` lists the exact paths, and `design.py` checks that their prompts are identical.
- **Reproduction check:** the training command is run again on those 30 starts (30 more new rollouts). The analysis compares the new action sequences bit for bit with the earlier ones.
- **Task 4 was run twice.** In the first run, one environment object was reset for all eight wordings of a start. In task 4 every further reset of the same object moves the wooden cabinet and the flat stove by up to 1.3 cm. These bodies have no joints, so LIBERO's saved initial state does not put them back, and the hash check failed for all 10 task-4 starts. All other tasks were bit-for-bit identical. `run.py` now builds a fresh environment for every rollout, and task 4 was rerun. The 80 first-run rollouts are kept in [`results_superseded/task4_shared_env`](results_superseded/task4_shared_env) and are not analysed; first-run rollouts whose scene was not shifted are reproduced exactly by the rerun.

[`protocol.json`](protocol.json) freezes all strings, cases and planned tests. It was written before any new rollout.

## Analysis

- **Paired tests:** two-sided exact McNemar tests on the 9 planned pairs of wordings, Holm-corrected.
- **Intervals:** 95% intervals from 5,000 bootstrap resamples of starts within each task.
- **2×2 factorial:** whether the steps are named × command vs. wish.
- **Text and model similarity:** a descriptive comparison of success with ROUGE-L overlap with the training command, and with OpenVLA's own decision state ([`probe.py`](probe.py)). The decision state is the last-layer hidden state that predicts the first action token, taken on the first frame of each start.

**Outputs** in `analysis/`:
- `summary.json`
- `episodes.csv` (one row per rollout)
- `fig_success.pdf`
- `fig_similarity.pdf`
- `numbers.tex` (the LaTeX macros the report reads)

## Reproduce (Windows PowerShell, from the repository root)

```powershell
$py = 'D:\openvla425-runtime\venv\Scripts\python.exe'   # environment from intent_study/requirements-5070ti.txt
& $py -B wording_study/design.py                          # rebuild protocol.json (sha256 is printed)
& $py -B wording_study/run.py --dry-run                   # how many cases are complete
& $py -B -u wording_study/run.py --workers 1 --max-starts 10  # run or resume; finished cases are skipped
& $py -B wording_study/probe.py                           # internal-state probe (GPU, about 10 minutes; rerun to resume)
python -I wording_study/analyze.py                        # statistics, figures and LaTeX numbers (CPU)
python -I report/check_length.py                          # the report must stay within 5 pages
```

The analysis needs only numpy, scipy and matplotlib. About 75 s per rollout on an RTX 5070 Ti; one worker uses about 6 GB of GPU memory.

**Windows note:** MuJoCo 3.1.6 leaves about 50 mesh files open each time robosuite builds or resets a scene, and the Windows C runtime allows only 512 open files per process. Scene construction then fails with "resource not found" for mesh files that exist. `run.py` raises the limit to 8,192 (`_setmaxstdio`), runs at most `--max-starts` starts per worker process before starting a fresh one, and retries scene construction. Episodes themselves are unchanged.
