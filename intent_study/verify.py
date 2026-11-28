"""Audit the actual OpenVLA artifacts without importing the policy or using a GPU.

Usage: python verify_intent_run.py PATH_TO_REPO [--allow-partial]
Writes a JSON audit to stdout. The default requires all 120 prescribed cases.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import imageio_ffmpeg
import numpy as np


CONDITIONS = ("direct", "indirect", "tidy", "context_direct")
HEX_DIGEST = re.compile("[0-9a-f]{64}")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decoded_frame_count(path):
    frames = imageio_ffmpeg.read_frames(
        str(path), pix_fmt="gray", bits_per_pixel=8,
        input_params=["-threads", "1", "-xerror"], output_params=["-threads", "1"],
    )
    try:
        metadata = next(frames)
        check(tuple(metadata["size"]) == (256, 256), f"{path}: unexpected decoded frame size")
        check(abs(metadata["fps"] - 20) < 0.01, f"{path}: unexpected decoded frame rate")
        return sum(1 for frame in frames if len(frame) == 256 * 256)
    finally:
        frames.close()


def audit(repo, partial):
    study = repo / "intent_study"
    root = study / "results"
    protocol = json.loads((study / "protocol.json").read_bytes())
    tasks = {task["id"]: task for task in protocol["tasks"]}
    check(set(tasks) == {0, 1, 2} and len(protocol["tasks"]) == 3, "Unexpected task IDs")
    check(protocol["conditions"] == list(CONDITIONS), "Unexpected conditions")
    check(protocol["initial_state_indices"] == list(range(10)), "Unexpected starting states")
    check(protocol["expected_rollouts"] == 120 and protocol["max_action_steps"] == 220, "Unexpected study plan")
    check(protocol["model_seed"] == 7 and protocol["environment_seed"] == 0, "Unexpected protocol seeds")
    expected = {f"task{t}_state{s:02d}_{c}": (t, s, c)
                for t in tasks for s in range(10) for c in CONDITIONS}
    provenance = {
        "protocol_sha256": file_hash(study / "protocol.json"),
        "evaluator_sha256": file_hash(study / "run.py"),
        "policy_code_sha256": file_hash(repo / "run_libero_4080.py"),
        "base_revision": protocol["checkpoint_revision"],
    }
    fingerprints = {}
    cells = {}
    counts = Counter()
    successes = Counter()
    hardware = set()
    installed_versions = set()
    actions_total = frames_total = 0
    for record in sorted(root.glob("*/result.json")):
        name = record.parent.name
        check(name in expected and name not in cells, f"Unexpected or duplicate result directory {name}")
        t, s, c = expected[name]
        row = json.loads(record.read_bytes())
        instruction = tasks[t]["instructions"][c]
        wording = instruction.rstrip().rstrip(".?!").lower()
        fields = {**provenance, "task_id": t, "task_label": tasks[t]["label"],
                  "initial_state_index": s, "condition": c, "instruction": instruction,
                  "prompt": f"In: What action should the robot take to {wording}?\nOut:",
                  "model": "base", "suite": "libero_spatial", "status": "complete",
                  "endpoint": "designated_bowl_on_plate", "environment_seed": 0, "model_seed": 7,
                  "video": "video.mp4", "video_fps": 20, "video_resolution": [256, 256]}
        for field, value in fields.items():
            check(row.get(field) == value, f"{name}: unexpected {field}")
        event = row["bowl_on_plate"]
        steps = row["steps"]
        check(type(event) is bool and row["success"] is event, f"{name}: invalid endpoint value")
        check(type(steps) is int and 1 <= steps <= 220, f"{name}: invalid action count")
        check(event or steps == 220, f"{name}: negative endpoint must exhaust horizon")
        check(row["wall_seconds"] > 0 and row["peak_torch_allocated_gib"] > 0, f"{name}: missing runtime evidence")
        fp = (row["initial_image_sha256"], row["initial_sim_state_sha256"])
        check(all(HEX_DIGEST.fullmatch(x) for x in fp), f"{name}: malformed starting fingerprint")
        check(fingerprints.setdefault((t, s), fp) == fp, f"{name}: divergent paired starting scene")
        actions = np.load(record.parent / "executed_actions.npy", allow_pickle=False)
        check(actions.shape == (steps, 7), f"{name}: action shape {actions.shape} != ({steps}, 7)")
        check(np.issubdtype(actions.dtype, np.floating) and np.isfinite(actions).all(), f"{name}: invalid action type/value")
        check(np.isin(actions[:, -1], [-1., 0., 1.]).all(), f"{name}: invalid executed gripper control")
        n_frames = decoded_frame_count(record.parent / "video.mp4")
        check(n_frames == steps + 1, f"{name}: decoded {n_frames} instead of {steps+1} frames")
        actions_total += steps
        frames_total += n_frames
        cells[name] = event
        counts[t, c] += 1
        successes[t, c] += int(event)
        hardware.add(row["gpu"])
        installed_versions.add(json.dumps(row["versions"], sort_keys=True))
    absent = sorted(expected.keys() - cells.keys())
    if not partial:
        check(not absent, f"{len(absent)} cases missing, including {absent[:4]}")
    check(len(hardware) <= 1 and len(installed_versions) <= 1, "Hardware or package versions changed across conditions")
    complete_blocks = sum(all(f"task{t}_state{s:02d}_{c}" in cells for c in CONDITIONS)
                          for t in tasks for s in range(10))
    for t in tasks:
        task_states = [fp for (task_id, _), fp in fingerprints.items() if task_id == t]
        check(len(set(task_states)) == len(task_states), f"Task {t}: duplicated starting states")
    old_path = repo / "final_project" / "data" / "all_models_results.json"
    old_image_matches = None
    if old_path.exists():
        old = {(r["task_id"], r["initial_state_index"]): r["initial_image_sha256"]
               for r in json.loads(old_path.read_bytes()) if r["model"] == "base" and r["variant"] == "original"}
        old_image_matches = sum(old.get(key) == fp[0] for key, fp in fingerprints.items())
    return {
        "status": "fully_verified" if not absent else "partial_artifacts_verified",
        "complete_cases": len(cells), "expected_cases": 120, "fully_paired_blocks": complete_blocks,
        "starting_scenes_observed": len(fingerprints),
        "starting_images_matching_previous_study": old_image_matches,
        "finite_actions_verified": actions_total, "video_files_decoded": len(cells),
        "video_frames_decoded": frames_total, "gpu": sorted(hardware),
        "versions": [json.loads(x) for x in sorted(installed_versions)],
        "by_condition": {c: {"events": sum(successes[t, c] for t in tasks),
                             "completed": sum(counts[t, c] for t in tasks)} for c in CONDITIONS},
        "by_task_and_condition": {
            str(t): {c: {"events": successes[t, c], "completed": counts[t, c]} for c in CONDITIONS}
            for t in tasks},
        "past_errors_now_recovered": sorted(p.parent.name for p in root.glob("*/error.json") if p.parent.name in cells),
        "unresolved_case_errors": sorted(p.parent.name for p in root.glob("*/error.json") if p.parent.name not in cells),
        "provenance": provenance,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.repo, args.allow_partial), indent=2))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        sys.exit(1)
