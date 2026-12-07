"""CPU audit of archived controls and independent-instruction rollouts.

Run python template_study/verify.py PATH_TO_REPO after collection. --partial
checks all records materialized so far and marks the report as incomplete.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import imageio_ffmpeg
import numpy as np


FORMS = ("direct", "indirect")
CELLS = ("original_direct", "original_indirect", "new_direct", "new_indirect")
REVISION = "962318cec55ac10993ff0f5f43eda9a270b4c873"
BASELINE_DIGEST = "4178f46fa2c13621baca9a31fc5122dc929e1fed04cb35a421eea52c2dae6842"
DIGEST_PATTERN = re.compile(r"[a-f0-9]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_fields(row, fields, path):
    for key, value in fields.items():
        require(type(row[key]) is type(value) and row[key] == value,
                f"{path}: unexpected {key}")


def verify_artifacts(directory, steps):
    actions = np.load(directory / "executed_actions.npy", allow_pickle=False)
    require(actions.shape == (steps, 7) and np.issubdtype(actions.dtype, np.floating)
            and np.isfinite(actions).all(), f"{directory}: invalid action array")
    require(np.isin(actions[:, -1], (-1.0, 0.0, 1.0)).all(),
            f"{directory}: invalid gripper command")
    path = directory / "video.mp4"
    # framecrc forces actual decoding. Its time base and timestamps are independent
    # of the result.json metadata and allow detection of missing/repeated frames.
    decoded = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
         "-threads", "1", "-i", str(path), "-map", "0:v:0", "-threads", "1",
         "-fps_mode", "passthrough", "-f", "framecrc", "-"],
        capture_output=True, text=True, errors="replace", check=False,
    )
    require(decoded.returncode == 0, f"{path}: {decoded.stderr.strip()}")
    lines = decoded.stdout.splitlines()
    require("#dimensions 0: 256x256" in lines and "#tb 0: 1/20" in lines,
            f"{path}: expected 256x256 at 20 frames per second")
    frames = [s.split(",") for s in lines if s and not s.startswith("#")]
    require(len(frames) == steps + 1, f"{path}: expected {steps+1} frames, got {len(frames)}")
    for i, parts in enumerate(frames):
        require(len(parts) == 6 and tuple(map(int, parts[:4])) == (0, i, i, 1)
                and int(parts[4]) > 0, f"{path}: malformed frame {i}")
    return len(frames)


def verify_summary(study, outcomes, counts, per_task):
    summary_file = study / "analysis/summary.json"
    if not summary_file.is_file():
        return False
    summary = json.loads(summary_file.read_bytes())
    require(summary["status"] == "complete" and summary["paired_scenes"] == 30,
            "Unexpected analysis status")
    require(summary["cells"] == counts and summary["by_task"] == per_task,
            "Published event counts disagree with the raw records")
    paired = {}
    sums = Counter()
    for t in range(3):
        for s in range(10):
            cells = {c: int(outcomes[t, s, c]) for c in CELLS}
            d = cells["new_direct"] - cells["original_direct"]
            w = cells["new_indirect"] - cells["original_indirect"]
            effects = dict(direct_change=d, indirect_change=w, gap_narrowing=w-d)
            sums.update(effects)
            paired[t, s] = {**cells, **effects}
    for effect, total in sums.items():
        require(abs(summary["effects"][effect]["delta_pp"] - total * 100 / 30) <= 0.00051,
                f"Reported {effect} disagrees with per-scene outcomes")
    with (study / "analysis/paired_scenes.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = int(row["task_id"]), int(row["initial_state_index"])
            require(key in paired, f"Unexpected or duplicate paired CSV row {key}")
            require(all(int(row[k]) == v for k, v in paired.pop(key).items()),
                    f"Wrong outcome or paired difference in CSV row {key}")
    require(not paired, "Paired CSV omits one or more scenes")
    return True


def audit(repo, partial=False):
    old = repo / "intent_study"
    new = repo / "template_study"
    protocol = json.loads((old / "protocol.json").read_bytes())
    prior = json.loads((old / "analysis/audit.json").read_bytes())
    require(prior["status"] == "fully_verified" and prior["fully_paired_blocks"] == 30,
            "Original experiment audit unavailable")
    provenance = dict(policy_code_sha256=digest(repo / "run_libero_4080.py"),
                      base_revision=REVISION)
    old_sha = dict(protocol_sha256=digest(old / "protocol.json"), evaluator_sha256=digest(old / "run.py"))
    require({**provenance, **old_sha} == prior["provenance"], "Archived protocol or evaluator differs")
    new_sha = dict(evaluator_sha256=digest(new / "run.py"), design_sha256=digest(new / "design.py"),
                   baseline_evaluator_sha256=old_sha["evaluator_sha256"],
                   baseline_protocol_sha256=old_sha["protocol_sha256"], template_id="instruction_then_question")
    fixed = dict(**provenance, status="complete", model="base", suite="libero_spatial",
                 endpoint="designated_bowl_on_plate", model_seed=7, environment_seed=0,
                 gpu="NVIDIA GeForce RTX 5070 Ti", versions=prior["versions"][0],
                 video="video.mp4", video_resolution=[256, 256], video_fps=20, timebase="simulation time")
    expected = {f"task{t}_state{s:02}_{f}": (t, s, f)
                for t in range(3) for s in range(10) for f in FORMS}
    observations = {}
    outcomes = {}
    totals = {}
    for group, root, sha in (("original", old, old_sha), ("new", new, new_sha)):
        paths = {p.parent.name: p for p in (root / "results").glob("*/result.json")}
        if group == "original":
            require(expected.keys() <= paths.keys(), "Missing archived direct or indirect control")
            archived = [json.loads(paths[k].read_bytes()) for k in sorted(expected)]
            serialized = json.dumps(archived, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            require(hashlib.sha256(serialized.encode("ascii")).hexdigest() == BASELINE_DIGEST,
                    "The archived 60 control records differ from the study inputs")
        else:
            require(paths.keys() <= expected.keys(), f"Unexpected follow-up IDs: {paths.keys()-expected.keys()}")
            missing = set(expected) - set(paths)
            require(partial or not missing, f"{len(missing)} follow-ups missing, including {sorted(missing)[:4]}")
        actions = frames = episodes = 0
        for name in sorted(expected.keys() & paths.keys()):
            path = paths[name]
            row = json.loads(path.read_bytes())
            t, s, f = expected[name]
            task = protocol["tasks"][t]
            instruction = task["instructions"][f]
            words = instruction.rstrip().rstrip(".?!").lower()
            prompt = (f"In: What action should the robot take to {words}?\nOut:" if group == "original"
                      else f"In: Instruction: {words}\nWhat action should the robot take?\nOut:")
            check_fields(row, dict(**fixed, **sha, task_id=t, task_label=task["label"],
                                   initial_state_index=s, condition=f, instruction=instruction, prompt=prompt), path)
            scene = (row["initial_image_sha256"], row["initial_sim_state_sha256"])
            require(all(DIGEST_PATTERN.fullmatch(x) for x in scene)
                    and observations.setdefault((t, s), scene) == scene, f"Unmatched initial scene: {path}")
            event, steps = row["bowl_on_plate"], row["steps"]
            require(type(event) is bool and row["success"] is event and type(steps) is int
                    and 1 <= steps <= 220 and (event or steps == 220), f"Invalid endpoint or steps: {path}")
            require(all(math.isfinite(row[k]) and row[k] > 0 for k in ("wall_seconds", "peak_torch_allocated_gib")),
                    f"Missing runtime evidence: {path}")
            frames += verify_artifacts(path.parent, steps)
            actions += steps
            episodes += 1
            outcomes[t, s, f"{group}_{f}"] = event
        totals[group] = dict(video_files_decoded=episodes, frames_decoded=frames, finite_7d_actions=actions)
    for t in range(3):
        require(len({observations[t, s] for s in range(10)}) == 10, f"Repeated initial state in task {t}")
    def count(task):
        result = {}
        for c in CELLS:
            values = [v for (t, _, cell), v in outcomes.items() if cell == c and (task is None or t == task)]
            result[c] = dict(on_plate=sum(values), trials=len(values))
        return result
    cells = count(None)
    by_task = {str(t): count(t) for t in range(3)}
    matched = sum(all((t, s, c) in outcomes for c in CELLS) for t in range(3) for s in range(10))
    verified_summary = matched == 30 and verify_summary(new, outcomes, cells, by_task)
    return dict(status="fully_verified" if matched == 30 else "partial",
                complete_new_cases=totals["new"]["video_files_decoded"], expected_new_cases=60,
                fully_paired_blocks=matched, artifacts=totals, cells=cells, by_task=by_task,
                analysis_cross_checked=verified_summary, gpu=fixed["gpu"], versions=fixed["versions"],
                base_revision=REVISION, policy_code_sha256=provenance["policy_code_sha256"],
                new_evaluator_sha256=new_sha["evaluator_sha256"], design_sha256=new_sha["design_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--partial", action="store_true", help="Allow incomplete new rollout collection.")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.repo, args.partial), indent=2))
    except (ValueError, TypeError, OSError, KeyError, RuntimeError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        sys.exit(1)
