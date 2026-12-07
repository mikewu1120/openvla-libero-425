"""Independently validate paired supplemental OpenVLA evaluations from disk (CPU only)."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np


TASKS = ("between_plate_ramekin", "next_to_ramekin", "table_center")
PHRASES = ("next to the ramekin", "next to the cookie box", "next to the plate")
FLAGS = {(0, 1), (0, 2), (0, 8)}
CODES = ("B1", "B2", "B3", "C1", "C2", "C3")
SOURCES = {"run.py": "evaluator_sha256", "conditions.py": "conditions_code_sha256",
           "supplement_ABC_conditions.csv": "conditions_sha256"}
PAIRED_FIELDS = ("initial_image_sha256", "initial_sim_state_sha256", "environment_seed",
                 "model_seed", "policy_code_sha256", "base_revision", "versions", "gpu",
                 "suite", "model", "task_label", "task_key", "initial_state_index")
RAW_FILES = {"result.json", "executed_actions.npy", "video.mp4"}


def require(test, detail):
    if not test:
        raise ValueError(detail)


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_archives(study, baseline):
    original = read_json(study / "environment/historical-data-sha256.json")
    paths = {p.relative_to(study.parent).as_posix() for project in ("intent_study", "template_study")
             for section in ("results", "analysis") for p in (study.parent / project / section).rglob("*")
             if p.is_file() and not p.name.startswith(".")}
    require(original.keys() == paths, "Round 1/2 file inventory changed")
    for rel, expected in original.items():
        require(sha256(study.parent / rel) == expected, f"Round 1/2 hash mismatch: {rel}")
    protected = read_json(baseline)
    for rel, expected in protected.items():
        require(sha256(study / rel) == expected, f"Protected A or input hash mismatch: {rel}")
    for section in ("results/A", "analysis/A"):
        actual = {p.relative_to(study).as_posix() for p in (study / section).rglob("*") if p.is_file()}
        expected = {p for p in protected if p.startswith(section + "/")}
        require(actual == expected, f"Protected {section} inventory changed")
    require(sum(p.startswith("results/A/") for p in protected) == 240, "Missing A artifacts in baseline")
    info = study / "analysis" / "BC" / "run_info"
    if not (info / "BC.pip-freeze.txt").exists():
        info = study / "logs"
    runtime_packages = (info / "BC.pip-freeze.txt").read_text(encoding="utf-8-sig").splitlines()
    reference_packages = (study / "environment/pip-freeze.txt").read_text(encoding="utf-8-sig").splitlines()
    require(sorted(runtime_packages) == sorted(reference_packages), "Recorded packages differ from A")
    bc_commit = (info / "BC.commit.txt").read_text(encoding="utf-8-sig").strip()
    require(re.fullmatch(r"[0-9a-f]{40}", bc_commit), "Missing start-of-BC commit")
    return {"historical_files_unchanged": len(original), "protected_files_unchanged": len(protected),
            "pre_BC_manifest_sha256": sha256(baseline), "runtime_packages_matching_A": len(runtime_packages),
            "BC_checkout_at_launch": bc_commit}


def check_inputs(study):
    provenance = read_json(study / "provenance.json")
    frozen = {"commit": provenance["commit"]}
    for name, field in SOURCES.items():
        frozen[field] = sha256(study / name)
        require(frozen[field] == provenance["source_hashes"][name], f"Frozen source changed: {name}")
    require(sha256(study / "environment/pip-freeze.txt") == provenance["pip_freeze_sha256"], "pip freeze changed")
    fields = {(r["task_key"], r["cond_id"]): r for r in read_csv(study / "supplement_ABC_conditions.csv")}
    scene = {}
    flags = set()
    for r in read_csv(study / "scene/first_frame_bowls.csv"):
        t, s = int(r["task_id"]), int(r["init_state_idx"])
        require((t, s) not in scene and r["task_key"] == TASKS[t], f"Duplicate/wrong scene {(t,s)}")
        scene[t, s] = r
        require((r["target"], r["other"], r["b3_location"]) ==
                ("akita_black_bowl_1", "akita_black_bowl_2", PHRASES[t]), f"Invalid B3 geometry {(t,s)}")
        unique = float(r["other_to_anchor_xy_cm"]) < float(r["target_to_anchor_xy_cm"])
        require(r["other_is_nearer_than_target"] == str(unique), f"Invalid B3 distance flag {(t,s)}")
        if not unique:
            flags.add((t, s))
    require(set(scene) == {(t, s) for t in range(3) for s in range(10)}, "Scene inventory differs")
    require(flags == FLAGS, f"Unexpected non-unique B3 cases: {flags}")
    for t, key in enumerate(TASKS):
        raw = {code: fields[key, code]["instruction"] for code in CODES + ("A1", "A2")}
        wish = raw["A2"].lower()
        require(wish.startswith("i'd like ") and wish.count(" to end up") == 1, f"C2 source: {key}")
        intended = "make " + wish.removeprefix("i'd like ").replace(" to end up", " end up", 1)
        require(raw["C2"] == intended and raw["C3"] == "i'd like you to " + raw["A1"], f"C2/C3: {key}")
        require(raw["B1"] == "" and raw["B2"] == "what is the weather like today", f"B1/B2: {key}")
        require(raw["B3"] == f"pick up the black bowl {PHRASES[t]} and place it on the plate", f"B3: {key}")
    return frozen, fields, scene


def check_episode(folder, condition, anchor, geometry, frozen, task, state, code):
    rid = f"task{task}_state{state:02}_{code}"
    row = read_json(folder / "result.json")
    expected = dict(frozen, run_id=rid, part=code[0], cond_id=code, task_id=task, task_key=TASKS[task],
                    init_state_idx=state, initial_state_index=state, template="orig", status="complete",
                    instruction=condition["instruction"], target_bowl=geometry["target"], other_bowl=geometry["other"],
                    endpoint="designated_bowl_on_plate", video="video.mp4", video_resolution=[256, 256], video_fps=20)
    eff = condition["instruction"].rstrip().rstrip(".?!").lower()
    require(eff == condition["model_instruction"], f"{rid}: normalized text")
    expected["full_prompt"] = f"In: What action should the robot take to {eff}?\nOut:"
    for key, value in expected.items():
        require(row[key] == value, f"{rid}: {key}")
    require(all(row[key] == anchor[key] for key in PAIRED_FIELDS), f"{rid}: A1 pairing")
    require(row["initial_sim_state_sha256"] == geometry["initial_sim_state_sha256"], f"{rid}: scene fingerprint")
    require(re.fullmatch("[0-9a-f]{32}", row["worker_id"]), f"{rid}: worker ID")
    require({p.name for p in folder.iterdir()} == RAW_FILES, f"{rid}: artifact inventory")
    steps, success = row["steps"], row["success"]
    require(type(steps) is int and 1 <= steps <= 220 and (success or steps == 220), f"{rid}: episode length")
    require(type(success) is bool and row["bowl_on_plate"] is success, f"{rid}: goal endpoint")
    ever, final, first = row["other_on_plate"], row["other_on_plate_final"], row["other_first_on_plate_step"]
    require(type(ever) is bool and type(final) is bool and (not final or ever), f"{rid}: other-bowl flags")
    require((type(first) is int and 1 <= first <= steps) if ever else first is None, f"{rid}: other first step")
    require(first != steps or final, f"{rid}: goal first reached at terminal step missing at endpoint")
    for key in ("target_max_lift_cm", "other_max_lift_cm"):
        require(math.isfinite(row[key]) and row[key] >= 0, f"{rid}: {key}")
    values = np.load(folder / "executed_actions.npy", allow_pickle=False)
    require(values.shape == (steps, 7) and np.issubdtype(values.dtype, np.floating)
            and np.isfinite(values).all(), f"{rid}: action array")
    require(np.isin(values[:, -1], [-1, 0, 1]).all(), f"{rid}: gripper command")
    capture = cv2.VideoCapture(str(folder / "video.mp4"))
    try:
        require(capture.isOpened() and capture.get(cv2.CAP_PROP_FPS) == 20, f"{rid}: video open/FPS")
        frames = 0
        while capture.grab():
            if frames in (0, steps):
                ok, image = capture.retrieve()
                require(ok and image is not None and image.shape == (256, 256, 3), f"{rid}: video frame {frames}")
            frames += 1
        require(frames == steps + 1, f"{rid}: {frames} decoded frames, expected {steps+1}")
    finally:
        capture.release()
    return row


def check_logs(paths, expected, partial):
    counts = {tag: Counter() for tag in ("START", "DONE")}
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            match = re.search(r"\b(START|DONE) (task\d+_state\d+_[BC]\d+)\b", line)
            if match:
                tag, rid = match.groups()
                counts[tag][rid] += 1
    for tag, runs in counts.items():
        require(all(n == 1 for n in runs.values()), f"Duplicate {tag}: {[r for r,n in runs.items() if n>1]}")
        if partial:
            require(expected <= runs.keys(), f"Published record(s) missing {tag}")
        else:
            require(expected == runs.keys(), f"Missing or extra {tag}: {expected ^ runs.keys()}")
    return {tag: len(runs) for tag, runs in counts.items()}


def summarize(rows, anchors):
    tab = defaultdict(Counter)
    b3 = defaultdict(Counter)
    ambiguous = []
    for k, r in sorted(rows.items()):
        t, s, code = k
        tab[code][str(t)] += int(r["success"])
        if code == "B3":
            cat = ("both" if r["success"] and r["other_on_plate"] else "other_only" if r["other_on_plate"]
                   else "original_only" if r["success"] else "neither")
            name = "flagged" if (t, s) in FLAGS else "unflagged"
            b3[name][cat] += 1
            b3["all"][cat] += 1
            if (t, s) in FLAGS:
                ambiguous.append({"task":t, "state":s, "outcome_ever":cat, "other_final":r["other_on_plate_final"]})
    for (t, s, code), r in sorted(anchors.items()):
        tab[code][str(t)] += int(r["success"])
    results = dict(success_counts_by_task=tab, b3_ever=b3, b3_flagged_cases=ambiguous)
    if len(rows) == 180:
        contrasts = {}
        merged = anchors | rows
        for left, right in (("A1", "C3"), ("C2", "A2"), ("A1", "C2"), ("A1", "C1")):
            pairs = [(merged[t,s,left]["success"], merged[t,s,right]["success"])
                     for t in range(3) for s in range(10)]
            left_only = pairs.count((True, False))
            right_only = pairs.count((False, True))
            n = left_only + right_only
            lo = min(left_only, right_only)
            exact = min(1.0, 2 * sum(math.comb(n, i) for i in range(lo + 1)) / 2**n)
            label = f"{'C0' if left == 'A1' else left}-{'C4' if right == 'A2' else right}"
            contrasts[label] = dict(left_only=left_only, right_only=right_only, exact=exact)
        cumulative = 0.0
        for i, record in enumerate(sorted(contrasts.values(), key=lambda r: r["exact"])):
            cumulative = max(cumulative, min(1.0, (4-i)*record["exact"]))
            record["holm"] = cumulative
        results["four_planned_paired_contrasts"] = contrasts
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("baseline", type=Path, help="Read-only file hash manifest captured before B/C")
    parser.add_argument("--run-log", type=Path, action="append", required=True, help="Raw worker stdout file; repeat if split")
    parser.add_argument("--partial", action="store_true", help="Validate only currently published results")
    parser.add_argument("--output", type=Path, help="Write machine-readable report to this new path")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    study = args.study
    preservation = check_archives(study, args.baseline)
    frozen, fields, scene = check_inputs(study)
    rows, anchors = {}, {}
    workers = defaultdict(set)
    for t, task in enumerate(TASKS):
        for s in range(10):
            for code in ("A1", "A2"):
                rid = f"task{t}_state{s:02}_{code}"
                row = read_json(study / "results" / "A" / rid / "result.json")
                require(row["run_id"] == rid and row["instruction"] == fields[task, code]["instruction"],
                        f"Wrong paired control: {rid}")
                anchors[t, s, code] = row
            a1, a2 = (anchors[t, s, name] for name in ("A1", "A2"))
            require(all(a1[k] == a2[k] for k in PAIRED_FIELDS), f"Paired control identity: {(t,s)}")
            for code in CODES:
                folder = study / "results" / code[0] / f"task{t}_state{s:02}_{code}"
                if args.partial and not (folder / "result.json").exists():
                    continue
                row = check_episode(folder, fields[task, code], a1, scene[t, s], frozen, t, s, code)
                rows[t, s, code] = row
                workers[t, s, code[0]].add(row["worker_id"])
    require(all(len(w) == 1 for w in workers.values()), "Split worker within an original B or C task/state group")
    ids = {r["run_id"] for r in rows.values()}
    counted = {r.parent.name for p in "BC" for r in (study / "results" / p).glob("*/result.json")}
    require(ids <= counted if args.partial else ids == counted, "Unexpected raw episode file(s)")
    logs = check_logs(args.run_log, ids, args.partial)
    summary = dict(status="partial" if args.partial else "verified", evaluated_records=len(rows),
                   paired_A_controls=60, steps_checked=sum(r["steps"] for r in rows.values()),
                   decoded_frames_checked=sum(1 + r["steps"] for r in rows.values()), worker_log_entries=logs,
                   **preservation, **summarize(rows, anchors))
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
