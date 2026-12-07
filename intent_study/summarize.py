"""Summarize paired LIBERO episodes from this study, on CPU."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load_cases(protocol, root, protocol_digest):
    cases = {}
    images = {}
    tasks = {task["id"]: task for task in protocol["tasks"]}
    for path in sorted(root.glob("*/result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") != "complete":
            continue
        task, state, condition = row["task_id"], row["initial_state_index"], row["condition"]
        key = (task, state, condition)
        if key in cases or task not in tasks or state not in protocol["initial_state_indices"]:
            raise ValueError(f"Duplicate or out-of-protocol case: {path}")
        if condition not in protocol["conditions"] or row["instruction"] != tasks[task]["instructions"][condition]:
            raise ValueError(f"Instruction disagrees with frozen protocol: {path}")
        if row.get("protocol_sha256") != protocol_digest:
            raise ValueError(f"Protocol digest mismatch: {path}")
        if type(row["bowl_on_plate"]) is not bool or row["bowl_on_plate"] is not row["success"] or not (1 <= row["steps"] <= protocol["max_action_steps"]):
            raise ValueError(f"Invalid simulator outcome or step count: {path}")
        image = row["initial_image_sha256"]
        if not image or images.setdefault((task, state), image) != image:
            raise ValueError(f"Initial observation differs across paired conditions: {path}")
        cases[key] = row
    return cases


def percentile(values, fraction):
    point = (len(values) - 1) * fraction
    lo = int(point)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (point - lo) * (values[hi] - values[lo])


def paired_contrast(cases, blocks, left, right, complete):
    task_diffs = defaultdict(list)
    for task, state in blocks:
        task_diffs[task].append(int(cases[task, state, left]["bowl_on_plate"]) - int(cases[task, state, right]["bowl_on_plate"]))
    diff = [item for items in task_diffs.values() for item in items]
    n = len(diff)
    counts = Counter(diff)
    result = {
        "comparison": f"{left} minus {right}",
        "complete_blocks": n,
        "higher_in_left": counts[1],
        "lower_in_left": counts[-1],
        "unchanged": counts[0],
        "difference_percentage_points": round(100 * sum(diff) / n, 3) if n else None,
        "paired_state_bootstrap_ci95_pp": None,
    }
    if complete:
        rng = random.Random(7)
        draws = sorted(
            100 * sum(sum(rng.choices(items, k=len(items))) for items in task_diffs.values()) / n
            for _ in range(5000)
        )
        result["paired_state_bootstrap_ci95_pp"] = [
            round(percentile(draws, quantile), 3) for quantile in (0.025, 0.975)
        ]
    return result


def summarize(protocol, cases, digest):
    task_ids = [task["id"] for task in protocol["tasks"]]
    conditions = protocol["conditions"]
    states = protocol["initial_state_indices"]
    planned = len(task_ids) * len(conditions) * len(states)
    blocks = [
        (task, state) for task in task_ids for state in states
        if all((task, state, condition) in cases for condition in conditions)
    ]
    complete = len(cases) == planned
    rates = []
    for task in [None, *task_ids]:
        for condition in conditions:
            outcomes = [row["bowl_on_plate"] for (t, _, c), row in cases.items() if c == condition and (task is None or t == task)]
            n = len(outcomes)
            rates.append({
                "task": "all" if task is None else task,
                "condition": condition,
                "events": sum(outcomes),
                "completed_episodes": n,
                "event_percent": round(100 * sum(outcomes) / n, 3) if n else None,
            })
    return {
        "protocol_sha256": digest,
        "status": "complete" if complete else "partial",
        "planned_rollouts": planned,
        "completed_rollouts": len(cases),
        "complete_paired_blocks": len(blocks),
        "planned_paired_blocks": len(task_ids) * len(states),
        "endpoint": protocol["endpoint"],
        "event_rates": rates,
        "paired_contrasts": [paired_contrast(cases, blocks, left, right, complete) for left, right in
                             [protocol["primary_comparison"], *protocol["secondary_comparisons"]]],
        "interval_method": "5,000 within-task paired bootstrap draws over starting states, conditional on these tasks and checkpoint. Intervals emitted only once all planned cases complete.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, help="Directory for summary.json and episodes.csv (default: print summary only)")
    args = parser.parse_args()
    data = args.protocol.read_bytes()
    protocol = json.loads(data)
    digest = hashlib.sha256(data).hexdigest()
    cases = load_cases(protocol, args.results, digest)
    summary = summarize(protocol, cases, digest)
    output = json.dumps(summary, indent=2) + "\n"
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(output, encoding="utf-8")
        fields = ["task_id", "initial_state_index", "condition", "instruction", "prompt", "bowl_on_plate", "steps", "initial_image_sha256", "initial_sim_state_sha256"]
        with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(cases[key] for key in sorted(cases))
    print(output, end="")


if __name__ == "__main__":
    main()
