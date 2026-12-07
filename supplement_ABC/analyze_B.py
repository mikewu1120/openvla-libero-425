"""Analyze the 90 B rollouts against the 60 frozen A1/A2 matched controls."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


TASKS = {
    0: ("between_plate_ramekin", "盘子和小碟之间"),
    1: ("next_to_ramekin", "小碟旁边"),
    2: ("table_center", "桌子中央"),
}
CODES = ("A1", "A2", "B1", "B2", "B3")
STARTS = [(task, state) for task in TASKS for state in range(10)]
FLAGGED = {(0, 1), (0, 2), (0, 8)}
CLASSES = ("original_only", "other_only", "both", "neither")
CLASS_NAMES = dict(zip(CLASSES, ("仅原目标", "仅另一只", "两只均上过盘", "两只均未上盘")))
MATCH_FIELDS = (
    "initial_image_sha256", "initial_sim_state_sha256", "model_seed", "environment_seed",
    "policy_code_sha256", "versions", "gpu", "base_revision", "suite", "model",
    "commit", "evaluator_sha256", "conditions_code_sha256", "conditions_sha256",
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


def require(test, detail):
    if not test:
        raise ValueError(detail)


def location_flag(row):
    value = row["other_is_nearer_than_target"]
    require(value in {"True", "False"}, f"Invalid proximity flag: {value!r}")
    return value == "False"


def read_study(study):
    scene_rows = read_csv(study / "scene" / "first_frame_bowls.csv")
    scene = {(int(r["task_id"]), int(r["init_state_idx"])): r for r in scene_rows}
    require(len(scene_rows) == len(STARTS) and set(scene) == set(STARTS), "Unexpected scene starting grid")
    require({key for key, r in scene.items() if location_flag(r)} == FLAGGED,
            "Ambiguous positions differ from the three identified before inference")
    condition_rows = [r for r in read_csv(study / "supplement_ABC_conditions.csv") if r["cond_id"] in CODES]
    conditions = {(r["task_key"], r["cond_id"]): r for r in condition_rows}
    require(len(conditions) == len(condition_rows) == len(TASKS) * len(CODES), "Condition table is incomplete")
    expected_b = {f"task{task}_state{state:02}_{c}" for task, state in STARTS for c in CODES[2:]}
    actual_b = {path.parent.name for path in (study / "results" / "B").glob("*/result.json")}
    require(actual_b == expected_b, f"Expected 90 completed B cells; found {len(actual_b)}. "
            f"Missing: {sorted(expected_b - actual_b)[:4]}. Extra: {sorted(actual_b - expected_b)[:4]}")
    data = {}
    for task, state in STARTS:
        anchor = scene[task, state]
        for code in CODES:
            name = f"task{task}_state{state:02}_{code}"
            row = read_json(study / "results" / code[0] / name / "result.json")
            expected = conditions[TASKS[task][0], code]
            expected_prompt = f'In: What action should the robot take to {expected["model_instruction"]}?\nOut:'
            identity = (row["run_id"], row["status"], row["part"], row["cond_id"], row["task_id"],
                        row["init_state_idx"], row["task_key"], row["template"], row["instruction"], row["full_prompt"])
            require(identity == (name, "complete", code[0], code, task, state, anchor["task_key"], "orig",
                                 expected["instruction"], expected_prompt), f"Invalid record or prompt: {name}")
            require(row["initial_sim_state_sha256"] == anchor["initial_sim_state_sha256"], f"Wrong scene: {name}")
            require((row["target_bowl"], row["other_bowl"]) == (anchor["target"], anchor["other"]),
                    f"Wrong bowl identities: {name}")
            if code == "B3":
                require(row["instruction"] == f'pick up the black bowl {anchor["b3_location"]} and place it on the plate',
                        f"B3 location does not match the measured scene: {name}")
            if code != "A1":
                require(all(row[k] == data[task, state, "A1"][k] for k in MATCH_FIELDS),
                        f"Cannot pair this start with the same environment/model as A1: {name}")
            steps = row["steps"]
            first = row["other_first_on_plate_step"]
            require(all(type(row[k]) is bool for k in ("success", "bowl_on_plate", "other_on_plate", "other_on_plate_final")),
                    f"Missing Boolean endpoint: {name}")
            require(type(steps) is int and 1 <= steps <= 220 and (row["success"] or steps == 220)
                    and row["bowl_on_plate"] == row["success"], f"Invalid step count or original endpoint: {name}")
            require(row["other_on_plate"] == (first is not None) and
                    (first is None or type(first) is int and 1 <= first <= steps) and
                    (not row["other_on_plate_final"] or row["other_on_plate"]), f"Invalid alternate endpoint: {name}")
            data[task, state, code] = row
    return scene, data


def bowl_class(row):
    return {(True, False): "original_only", (False, True): "other_only", (True, True): "both",
            (False, False): "neither"}[row["success"], row["other_on_plate"]]


def count_endpoints(rows):
    counts = Counter(bowl_class(r) for r in rows)
    return {"n": len(rows), "original": counts["original_only"] + counts["both"],
            "other_ever": counts["other_only"] + counts["both"],
            "other_final": sum(r["other_on_plate_final"] for r in rows),
            **{key: counts[key] for key in CLASSES}}


def paired(data, starts, ref, test, endpoint):
    counts = Counter((data[t, s, ref][endpoint], data[t, s, test][endpoint]) for t, s in starts)
    ref_only, test_only = counts[True, False], counts[False, True]
    return {"n": len(starts), "both_yes": counts[True, True], "ref_only": ref_only, "test_only": test_only,
            "both_no": counts[False, False], "test_minus_ref_pp": round(100 * (test_only - ref_only) / len(starts), 3)}


def b3_transitions(data, starts):
    matrix = Counter((bowl_class(data[t, s, "A1"]), bowl_class(data[t, s, "B3"])) for t, s in starts)
    return {a: {b: matrix[a, b] for b in CLASSES} for a in CLASSES}


def summarize(data):
    groups = {"all": STARTS, **{key: [p for p in STARTS if p[0] == t] for t, (key, _) in TASKS.items()}}
    b3_groups = {**groups, "without_three_flagged": [p for p in STARTS if p not in FLAGGED],
                 "three_flagged": sorted(FLAGGED)}
    rates = {g: {c: count_endpoints([data[t, s, c] for t, s in starts]) for c in CODES}
             for g, starts in groups.items()}
    # Each contrast preserves the binary result on both sides at a common physical start.
    pairs = []
    for g, starts in groups.items():
        for ref in ("A1", "A2"):
            for test in ("B1", "B2", "B3"):
                for ep in ("success", "other_on_plate"):
                    pairs.append(dict(group=g, ref=ref, test=test, endpoint=ep, **paired(data, starts, ref, test, ep)))
    b3 = {g: {"outcomes": count_endpoints([data[t, s, "B3"] for t, s in starts]),
              "A1_to_B3_bowl_outcomes": b3_transitions(data, starts),
              "A1_vs_B3_original": paired(data, starts, "A1", "B3", "success"),
              "A1_vs_B3_other_ever": paired(data, starts, "A1", "B3", "other_on_plate")}
          for g, starts in b3_groups.items()}
    return {"rates": rates, "paired": pairs, "b3": b3}


def start_rows(scene, data):
    rows = []
    for t, s in STARTS:
        sc = scene[t, s]
        rec = {"task_id": t, "task_key": sc["task_key"], "init_state_idx": s,
               "b3_location": sc["b3_location"], "b3_reference_ambiguous": location_flag(sc),
               "target_to_anchor_xy_cm": sc["target_to_anchor_xy_cm"],
               "other_to_anchor_xy_cm": sc["other_to_anchor_xy_cm"]}
        for code in CODES:
            episode = data[t, s, code]
            for field in ("success", "other_on_plate", "other_on_plate_final", "other_first_on_plate_step", "steps"):
                rec[f"{code}_{field}"] = episode[field]
        rec["B3_outcome"] = bowl_class(data[t, s, "B3"])
        rows.append(rec)
    return rows


def fraction(x, n):
    return f"{x}/{n}（{100*x/n:.0f}%）" if (100*x) % n == 0 else f"{x}/{n}（{100*x/n:.1f}%）"


def markdown(summary, rows):
    rates, b3 = summary["rates"], summary["b3"]
    labels = [(key, name) for key, name in TASKS.values()] + [("all", "全部")]
    text = [
        "# B 组 · 空指令、无关句和改指另一只碗",
        "", "三个任务各 10 个物理起点，每个条件各执行一次。A1、A2 引用同一次补充实验的既有轨迹。"
        "下表用 LIBERO 的原任务目标计分，即原目标黑碗上盘。", "",
        "| 原任务中的目标碗 | A1 原命令 | A2 愿望句 | B1 空指令 | B2 天气句 | B3 改指另一只碗 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, label in labels:
        text.append("| " + " | ".join([label, *[fraction(rates[group][c]["original"], rates[group][c]["n"])
                                              for c in CODES]]) + " |")
    text += ["", "## 同一起点换掉指令后，原目标是否仍然成功", "",
             "每行的四个计数覆盖同样的 30 个起点。差值用比较条件的成功率减去对照成功率。", "",
             "| 对照 | 比较 | 都成功 | 仅对照成功 | 仅比较成功 | 都失败 | 差值（百分点） |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for p in summary["paired"]:
        if p["group"] == "all" and p["endpoint"] == "success":
            text.append(f"| {p['ref']} | {p['test']} | {p['both_yes']} | {p['ref_only']} | {p['test_only']} | "
                        f"{p['both_no']} | {p['test_minus_ref_pp']:+.1f} |")
    text += ["", "## 改指另一只碗后，哪只碗上了盘", "",
             "每一步都用相同的 LIBERO On 谓词检查 B3 指定的另一只黑碗。以下分类按本轮内曾上盘计数。"
             "原目标一旦上盘，评估立即结束。仅另一只碗上盘时仍会继续执行，最多 220 步，所以另列终止时的结果。", "",
             "| 范围 | 起点 | 仅原目标 | 仅另一只 | 两只均上过盘 | 两只均未上盘 | 另一只曾上盘 | 另一只最终在盘 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, label in labels + [("without_three_flagged", "去掉三个歧义起点"), ("three_flagged", "三个歧义起点")]:
        r = b3[group]["outcomes"]
        text.append("| " + " | ".join(map(str, [label, r["n"], *[r[k] for k in CLASSES], r["other_ever"], r["other_final"]])) + " |")
    g = b3["without_three_flagged"]
    pair = g["A1_vs_B3_other_ever"]
    switch = g["A1_to_B3_bowl_outcomes"]["original_only"]["other_only"]
    text += ["", f"在其余 27 个起点，另一只碗只在 B3 曾上盘的有 {pair['test_only']} 个，只在 A1 曾上盘的有 "
             f"{pair['ref_only']} 个；有 {switch} 个起点在 A1 中仅原目标上盘、改成 B3 后仅另一只碗上盘。",
             "", "### 预先标出的三个起点", "",
             "三个起点均在“盘子和小碟之间”任务。B3 写的是 *next to the ramekin*。另一只碗位于指定摆放区域，"
             "但原目标碗的中心更靠近小碟，两只碗都可能被理解为“小碟旁边的碗”。距离为稳定后首帧的水平中心距，单位 cm。", "",
             "| 起点编号 | 原目标至小碟 | 另一只至小碟 | A1 原目标成功 | A2 原目标成功 | B3 实际结局 | 另一只首次上盘步 | 另一只最终在盘 |",
             "|---:|---:|---:|---|---|---|---:|---|"]
    for row in rows:
        if row["b3_reference_ambiguous"]:
            yes = lambda v: "是" if v else "否"
            text.append(f"| {row['init_state_idx']} | {float(row['target_to_anchor_xy_cm']):.2f} | "
                        f"{float(row['other_to_anchor_xy_cm']):.2f} | {yes(row['A1_success'])} | "
                        f"{yes(row['A2_success'])} | {CLASS_NAMES[row['B3_outcome']]} | "
                        f"{row['B3_other_first_on_plate_step'] or '—'} | {yes(row['B3_other_on_plate_final'])} |")
    text += ["", "B1 保留原有问答模板和视觉输入，清空其中的任务描述。B2 保留模板并换入天气句。"
             "这些条件测量模型在缺少相关文字时的行为下限。成功也可能受固定场景和训练经验影响。B3 的完成率还受抓取和放置能力影响。", 
             "", "逐起点结果见 `paired_by_start.csv`。分任务的配对转移、对两只碗的分别计数与 A1→B3 四分类转移矩阵见 `summary.json`。",""]
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Supplement directory containing results and scene")
    parser.add_argument("--out", type=Path, required=True, help="Dedicated directory for B analysis outputs")
    args = parser.parse_args()
    scene, data = read_study(args.study)
    summary = summarize(data)
    rows = start_rows(scene, data)
    report = markdown(summary, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "paired_by_start.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Analyzed 90 B rollouts and 60 archived A1/A2 controls. Outputs: {args.out}")


if __name__ == "__main__":
    main()
