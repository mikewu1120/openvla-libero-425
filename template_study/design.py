"""Validate the historical controls and analyze the paired prompt-template experiment."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
template_id = "instruction_then_question"
FORMS = ("direct", "indirect")
TASKS = range(3)
STATES = range(10)
BASELINE_ROWS_SHA256 = "4178f46fa2c13621baca9a31fc5122dc929e1fed04cb35a421eea52c2dae6842"
PROTOCOL_SHA256 = "08c7b8d93391c927010065f2a3aca28cc5ccdea2bcbdc17556cf91a5dc219c14"
MODEL_REVISION = "962318cec55ac10993ff0f5f43eda9a270b4c873"
CELLS = ("original_direct", "original_indirect", "new_direct", "new_indirect")
EFFECTS = ("direct_change", "indirect_change", "gap_narrowing")


def neutral_prompt(instruction):
    wording = instruction.rstrip().rstrip(".?!").lower()
    return f"In: Instruction: {wording}\nWhat action should the robot take?\nOut:"


def read_records(directory, *, historical):
    rows = {}
    for path in sorted(directory.glob("*/result.json")):
        row = json.loads(path.read_bytes())
        if historical and row["condition"] in ("context_direct", "tidy"):
            continue
        key = (row["task_id"], row["initial_state_index"], row["condition"])
        t, s, form = key
        expected_dir = f"task{t}_state{s:02d}_{form}"
        if (key in rows or type(t) is not int or t not in TASKS or type(s) is not int or s not in STATES
                or form not in FORMS or path.parent.name != expected_dir or row["status"] != "complete"
                or type(row["bowl_on_plate"]) is not bool or type(row["steps"]) is not int
                or not 1 <= row["steps"] <= 220 or (not row["bowl_on_plate"] and row["steps"] != 220)):
            raise ValueError(f"Invalid case: {path}")
        if not historical:
            for filename in ("video.mp4", "executed_actions.npy"):
                artifact = path.parent / filename
                if not artifact.is_file() or not artifact.stat().st_size:
                    raise ValueError(f"Missing artifact: {artifact}")
        rows[key] = row
    return rows


def load_baseline(repo=None):
    study = (Path(repo) if repo is not None else ROOT) / "intent_study"
    protocol_bytes = (study / "protocol.json").read_bytes()
    if hashlib.sha256(protocol_bytes).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("The original 120-rollout protocol differs from the audited experiment.")
    protocol = json.loads(protocol_bytes)
    audit = json.loads((study / "analysis/audit.json").read_bytes())
    if (audit["status"], audit["fully_paired_blocks"], audit["provenance"]["base_revision"]) != (
            "fully_verified", 30, MODEL_REVISION):
        raise ValueError("The original audit does not describe this 30-scene experiment.")
    rows = read_records(study / "results", historical=True)
    # Hash canonical JSON to authenticate the exact 60 historical rows across checkout newline formats.
    payload = json.dumps(list(rows.values()), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if len(rows) != 60 or hashlib.sha256(payload.encode("ascii")).hexdigest() != BASELINE_ROWS_SHA256:
        raise ValueError("Expected the 60 original direct and indirect rows from the verified RTX 5070 Ti run.")
    for (t, s, form), row in rows.items():
        instruction = protocol["tasks"][t]["instructions"][form]
        wording = instruction.rstrip().rstrip(".?!").lower()
        prompt = f"In: What action should the robot take to {wording}?\nOut:"
        if row["instruction"] != instruction or row["prompt"] != prompt:
            raise ValueError(f"Historical instruction mismatch at {(t, s, form)}")
        direct = rows[t, s, "direct"]
        for field in ("initial_image_sha256", "initial_sim_state_sha256"):
            if row[field] != direct[field]:
                raise ValueError(f"Historical {field} mismatch at {(t, s, form)}")
    return rows


def paired_scenes(old, new):
    for key, row in new.items():
        baseline = old[key]
        if row["template_id"] != template_id or row["prompt"] != neutral_prompt(baseline["instruction"]):
            raise ValueError(f"Wrong treatment for {key}")
        for field in ("instruction", "model", "base_revision", "policy_code_sha256", "gpu", "versions",
                      "environment_seed", "model_seed", "initial_image_sha256", "initial_sim_state_sha256"):
            if row[field] != baseline[field]:
                raise ValueError(f"Paired measurement mismatch for {key}: {field}")
    scenes = []
    for t in TASKS:
        for s in STATES:
            if all((t, s, f) in new for f in FORMS):
                four = [int(group[t, s, f]["bowl_on_plate"]) for group in (old, new) for f in FORMS]
                direct_change = four[2] - four[0]
                indirect_change = four[3] - four[1]
                scenes.append({"task_id": t, "initial_state_index": s, **dict(zip(CELLS, four)),
                               "direct_change": direct_change, "indirect_change": indirect_change,
                               "gap_narrowing": indirect_change - direct_change})
    return scenes


def cell_counts(group):
    return {key: {"on_plate": sum(r[key] for r in group), "trials": len(group)} for key in CELLS}


def summarize(scenes):
    if len(scenes) != 30:
        raise ValueError("All 30 four-way scene matches are required for the final analysis.")
    strata = [[r for r in scenes if r["task_id"] == t] for t in TASKS]
    scale = 100 / len(scenes)
    draws = {key: [] for key in EFFECTS}
    rng = random.Random(7)
    for _ in range(5000):
        sample = [row for group in strata for row in rng.choices(group, k=len(group))]
        for key in EFFECTS:
            draws[key].append(scale * sum(r[key] for r in sample))
    effects = {}
    for key in EFFECTS:
        dist = sorted(draws[key])
        effects[key] = {"delta_pp": round(scale * sum(r[key] for r in scenes), 3),
                        "ci95_pp": [round(dist[124], 3), round(dist[4874], 3)],
                        "positive_scenes": sum(r[key] > 0 for r in scenes),
                        "negative_scenes": sum(r[key] < 0 for r in scenes),
                        "unchanged_scenes": sum(r[key] == 0 for r in scenes)}
    return {"status": "complete", "paired_scenes": len(scenes), "cells": cell_counts(scenes),
            "by_task": {t: cell_counts(group) for t, group in zip(TASKS, strata)}, "effects": effects,
            "interval_method": "5000 paired bootstrap draws stratified by the three fixed tasks; "
                               "empirical 2.5% and 97.5% quantiles, seed 7.",
            "gap_narrowing": "(new_indirect - original_indirect) - (new_direct - original_direct), "
                             "in percentage points; positive means the direct advantage decreased."}


def analyze():
    old = load_baseline()
    new = read_records(HERE / "results", historical=False)
    scenes = paired_scenes(old, new)
    print(f"Validated {len(old)}/60 original cases, {len(new)}/60 new cases, {len(scenes)}/30 four-way scene matches.")
    if len(scenes) < 30:
        print("Analysis pending. Run template_study/run.py to finish collecting the paired scenes.")
        return
    result = summarize(scenes)
    directory = HERE / "analysis"
    directory.mkdir(exist_ok=True)
    with (directory / "paired_scenes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scenes[0]))
        writer.writeheader()
        writer.writerows(scenes)
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for cell, value in result["cells"].items():
        print(f"{cell}: {value['on_plate']}/{value['trials']} bowl-on-plate events")
    for label, data in result["effects"].items():
        lo, hi = data["ci95_pp"]
        print(f"{label}: {data['delta_pp']:+.1f} pp (paired bootstrap 95% CI {lo:+.1f}, {hi:+.1f})")
    print(f"Per-task counts and per-scene outcomes: {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze", required=True, action="store_true")
    parser.parse_args()
    analyze()
