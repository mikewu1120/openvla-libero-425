"""Read the resolved experiment CSV and construct the exact policy prompts."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK_IDS = {"between_plate_ramekin": 0, "next_to_ramekin": 1, "table_center": 2}
TEMPLATES = {
    "orig": "In: What action should the robot take to {instruction}?\nOut:",
    "new": "In: Instruction: {instruction}\nWhat action should the robot take?\nOut:",
}


def model_instruction(raw):
    # Exact first-/second-round policy-input normalization. The CSV also retains verbatim raw English.
    return raw.rstrip().rstrip(".?!").lower()


def load_conditions(path=None):
    path = Path(path) if path else HERE / "supplement_ABC_conditions.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    seen = set()
    for row in rows:
        cid = row["cond_id"]
        task = TASK_IDS[row["task_key"]]
        count = int(row["n_starts"])
        if ((task, cid) in seen or cid[:1] != row["part"] or count != 10
                or row["template"] != ("new" if cid == "A4" else "orig")):
            raise ValueError(f"Invalid study condition: {row}")
        seen.add((task, cid))
        raw = row["instruction"]
        effective = model_instruction(raw)
        if (raw == "") != (cid == "B1") or "<" in raw or row["model_instruction"] != effective:
            raise ValueError(f"Unexpected instruction for task {task}, {cid}")
        row.update(task_id=task, n_starts=count,
                   full_prompt=TEMPLATES[row["template"]].format(instruction=effective))
    required = {(t, c) for t in range(3) for c in ("A1", "A2", "B1", "B2", "B3", "C1", "C2", "C3")}
    required.update({(1, "A3"), (1, "A4")})
    if seen != required:
        raise ValueError(f"The experimental cells differ from the 26 specified cells: {seen ^ required}")
    return rows
