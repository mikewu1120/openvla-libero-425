"""Freeze the 10-task wording study before any rollout: exact strings, cases, data sources and planned tests."""
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = "In: What action should the robot take to {instruction}?\nOut:"

# LIBERO-Spatial task order (LIBERO/libero/libero/benchmark/libero_suite_task_map.py).
TASK_NAMES = [
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
]

# Each wording keeps the object, its location phrase and the destination. Only the surface form changes.
CONDITIONS = {
    "orig": "pick up the black bowl {loc} and place it on the plate",            # LIBERO training command
    "grab": "grab the black bowl {loc} and put it onto the plate",               # synonym verbs, same structure
    "para1": "place the black bowl located {loc} onto the plate",                # study-1 paraphrase 1
    "para2": "find the black bowl {loc}, then move it onto the plate",           # study-1 paraphrase 2
    "endstate": "make the black bowl {loc} end up on the plate",                 # command, goal only, no steps
    "wish": "i'd like the black bowl {loc} to end up on the plate",              # wish, goal only, no steps
    "wish_steps": "i'd like you to pick up the black bowl {loc} and place it on the plate",  # wish with steps
    "empty": "",                                                                 # no task words
}
DESCRIPTION = {
    "orig": "benchmark training command", "grab": "synonym verbs (grab/put), same structure",
    "para1": "paraphrase: place ... located ... onto", "para2": "paraphrase: find ..., then move ... onto",
    "endstate": "command naming only the end state", "wish": "wish naming only the end state",
    "wish_steps": "wish that contains the full training command", "empty": "empty instruction (control)",
}

# Study-1 paraphrases for tasks 0-2 are reused verbatim (task 2 used a reworded location phrase).
STUDY1 = json.loads((ROOT / "final_project/data/original_protocol.json").read_bytes())["tasks"]

# Tasks 0-2 were already run on this PC (RTX 5070 Ti) with the identical template, starts and seeds.
EXISTING = {
    "orig": "supplement_ABC/results/A/task{t}_state{s:02}_A1",
    "wish": "supplement_ABC/results/A/task{t}_state{s:02}_A2",
    "empty": "supplement_ABC/results/B/task{t}_state{s:02}_B1",
    "grab": "supplement_ABC/results/C/task{t}_state{s:02}_C1",
    "endstate": "supplement_ABC/results/C/task{t}_state{s:02}_C2",
    "wish_steps": "supplement_ABC/results/C/task{t}_state{s:02}_C3",
}


def model_instruction(raw):
    # Same normalization as the earlier follow-up studies.
    return raw.rstrip().rstrip(".?!").lower()


def main():
    tasks = []
    for tid, name in enumerate(TASK_NAMES):
        language = name.replace("_", " ")
        loc = re.fullmatch(r"pick up the black bowl (.+) and place it on the plate", language).group(1)
        instructions = {c: model_instruction(t.format(loc=loc)) for c, t in CONDITIONS.items()}
        if tid < 3:
            study1 = STUDY1[tid]
            assert study1["id"] == tid and study1["original"] == language
            instructions["para1"], instructions["para2"] = study1["paraphrase_1"], study1["paraphrase_2"]
            for c, pattern in EXISTING.items():
                old = json.loads((ROOT / pattern.format(t=tid, s=0) / "result.json").read_bytes())
                instructions[c] = model_instruction(old["instruction"])
                assert old["full_prompt"] == TEMPLATE.format(instruction=instructions[c]), (tid, c)
            run = ["orig", "para1", "para2"]   # orig is rerun only as a reproduction check
        else:
            run = list(CONDITIONS)
        assert instructions["orig"] == language
        tasks.append(dict(id=tid, language=language, location=loc, instructions=instructions,
                          run_conditions=run, existing_conditions=sorted(EXISTING) if tid < 3 else []))
    states = list(range(10))
    n_new = sum(len(t["run_conditions"]) for t in tasks) * len(states)
    protocol = {
        "experiment": "Meaning-preserving rewrites of LIBERO-Spatial commands across all 10 tasks",
        "question": "Does OpenVLA respond to what an instruction means or to how it is worded?",
        "suite": "libero_spatial",
        "checkpoint": "openvla/openvla-7b-finetuned-libero-spatial",
        "checkpoint_revision": "962318cec55ac10993ff0f5f43eda9a270b4c873",
        "quantization": "NF4", "gpu": "NVIDIA GeForce RTX 5070 Ti",
        "template": TEMPLATE,
        "conditions": DESCRIPTION,
        "tasks": tasks,
        "initial_state_indices": states,
        "settle_steps": 10, "max_action_steps": 220, "model_seed": 7, "environment_seed": 0,
        "endpoint": "LIBERO goal predicate (designated black bowl on the plate) reached within 220 actions",
        "new_rollouts": n_new,
        "reused_rollouts": {"source": "supplement_ABC (A1, A2, B1, C1, C2, C3) on tasks 0-2, same PC, template, starts and seeds",
                            "conditions": EXISTING, "count": 6 * 3 * len(states)},
        "reproduction_check": "orig is rerun on tasks 0-2; per-start outcomes are compared with supplement_ABC A1",
        "order": "start-major: for each start index, every task, every condition, so a partial run stays balanced",
        "planned_analysis": {
            "unit": "100 matched starts (10 tasks x 10 starts); every wording is run from the same simulator state",
            "rates": "success counts per wording, overall and per task; 95% intervals from 5,000 bootstrap resamples of starts within each task",
            "family": [["orig", "grab"], ["orig", "para1"], ["orig", "para2"], ["orig", "endstate"],
                       ["orig", "wish"], ["orig", "wish_steps"], ["wish_steps", "wish"], ["endstate", "wish"],
                       ["wish", "empty"]],
            "tests": "two-sided exact McNemar test on discordant starts for each pair in the family; Holm correction over the 9 tests",
            "factorial": "2x2 on orig/endstate/wish_steps/wish: effect of naming the steps within each sentence form, and of sentence form with and without steps",
            "text_analysis": "descriptive: per task and wording, relate success to (a) word-level overlap with the training command (ROUGE-L F1, shared content words) and (b) OpenVLA's own last-layer state at the first action position compared with the training command (cosine similarity, measured on the first frame of each start)",
        },
        "scope": "One frozen checkpoint, one model seed, 10 tasks of one suite, 10 starts per task, one string per wording per task. All wordings are hand-written and keep the object, location and destination.",
    }
    text = json.dumps(protocol, indent=2, ensure_ascii=False) + "\n"
    (HERE / "protocol.json").write_text(text, encoding="utf-8")
    print(f"protocol.json sha256 {hashlib.sha256(text.encode()).hexdigest()}; new rollouts {n_new}")
    for t in tasks:
        print(t["id"], t["run_conditions"])
        for c, s in t["instructions"].items():
            print(f"   {c:10s} {s!r}")


if __name__ == "__main__":
    main()
