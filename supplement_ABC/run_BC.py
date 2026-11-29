"""Evaluate each of the six new wording conditions once on each paired start."""
import json
import subprocess
import sys
from pathlib import Path

from run import build_plan, load_baseline, load_conditions, provenance, published, scene_paths


def main():
    study = Path(__file__).resolve().parent
    baseline = load_baseline()
    frozen = provenance()
    conditions = load_conditions()
    plans = {part: build_plan(part, conditions, baseline, frozen) for part in ("B", "C")}
    for task in range(3):
        for state in range(10):
            for control in ("A1", "A2"):
                name = f"task{task}_state{state:02}_{control}"
                row = json.loads((study / "results" / "A" / name / "result.json").read_bytes())
                if row["run_id"] != name or row["status"] != "complete":
                    raise ValueError(f"Missing paired control: {name}")

    for task in range(3):
        for state in range(10):
            for part, plan in plans.items():
                cases = plan[task, state]
                if published(cases):
                    continue
                _, staging = scene_paths(cases)
                if staging.exists() and any(staging.iterdir()) and not (staging / "scene.ready.json").exists():
                    raise RuntimeError(f"Inspect existing episode files before resuming: {staging}")
                subprocess.run(
                    [sys.executable, "-B", "-u", str(study / "run.py"), "--part", part,
                     "--worker-task", str(task), "--starts", str(state)],
                    cwd=study.parent, check=True,
                )
                if not published(cases):
                    raise RuntimeError(f"Missing output for {part} task {task} start {state}")
            print(f"Paired start complete: task {task} start {state}", flush=True)
    print("B 90/90 and C 90/90 complete.", flush=True)


if __name__ == "__main__":
    main()
