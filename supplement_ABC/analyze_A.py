"""Independently audit the 80 fresh A rollouts and their within/across-batch comparisons.

From the study root: python -B analyze_A.py
Use --partial to check the published recordings available so far without writing a report.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
GROUPS = ("A1", "A2", "A3", "A4")
TASK_KEYS = ("between_plate_ramekin", "next_to_ramekin", "table_center")
TASK_NAMES = ("盘子和小碟之间", "小碟旁", "桌面中央")
ENDPOINT_FIELDS = ("run_id", "part", "cond_id", "task_id", "task_key", "init_state_idx", "template",
                   "instruction", "full_prompt", "success", "steps", "target_max_lift_cm", "other_max_lift_cm",
                   "other_on_plate", "other_on_plate_final", "initial_image_sha256", "initial_sim_state_sha256",
                   "worker_id", "commit")
SCENE_FIELDS = ("initial_image_sha256", "initial_sim_state_sha256")
RUNTIME_FIELDS = ("gpu", "versions", "base_revision", "model_seed", "environment_seed", "policy_code_sha256")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def checked_csv_index(rows, fields):
    index = {tuple(row[k] for k in fields): row for row in rows}
    require(len(index) == len(rows), "Duplicate keys in a source CSV")
    return index


def action_comparison(current, reference):
    """Compare raw bytes, including signed zero; step 1 is the first action after settling."""
    shared = min(len(current), len(reference))
    if current.dtype.str != reference.dtype.str:
        return dict(first_action_bitwise_equal=False, first_shared_action_difference_step=1,
                    first_trajectory_difference_step=1, equal_prefix_steps=0,
                    difference_kind="action_dtype", all_actions_bitwise_equal=False)
    cur_bytes = np.ascontiguousarray(current[:shared]).view(np.uint8).reshape(shared, -1)
    ref_bytes = np.ascontiguousarray(reference[:shared]).view(np.uint8).reshape(shared, -1)
    different = np.flatnonzero(np.any(cur_bytes != ref_bytes, axis=1))
    first = int(different[0]) + 1 if different.size else None
    if first is not None:
        kind, missing = "different_action", first
    elif len(current) != len(reference):
        kind = "current_ended_first" if len(current) < len(reference) else "reference_ended_first"
        missing = shared + 1
    else:
        kind, missing = "identical", None
    return dict(first_action_bitwise_equal=first != 1, first_shared_action_difference_step=first,
                first_trajectory_difference_step=missing, equal_prefix_steps=first-1 if first else shared,
                difference_kind=kind, all_actions_bitwise_equal=kind == "identical")


def reference_for(repo, study, cond, task, state):
    stem = f"task{task}_state{state:02d}_"
    if cond == "A3":
        return study / "results/A" / (stem+"A1"), "本批 A1"
    if cond == "A4":
        return repo / "template_study/results" / (stem+"direct"), "第二轮新模板直接命令"
    return (repo / "intent_study/results" / (stem+("indirect" if cond == "A2" else "direct")),
            "第一轮愿望句" if cond == "A2" else "第一轮直接命令")


def load_case(folder, decoded, verify, cache):
    if folder not in cache:
        row = read_json(folder / "result.json")
        require(row.get("status") == "complete" and type(row["success"]) is bool, f"Invalid status: {folder}")
        steps = row["steps"]
        require(type(steps) is int and 1 <= steps <= 220 and (row["success"] or steps == 220),
                f"Invalid episode length: {folder}")
        a = np.load(folder / "executed_actions.npy", allow_pickle=False)
        require(a.shape == (steps, 7) and np.issubdtype(a.dtype, np.floating) and np.isfinite(a).all(),
                f"Invalid action artifact: {folder}")
        if "bowl_on_plate" in row:
            require(row["bowl_on_plate"] is row["success"], f"Conflicting goal fields: {folder}")
        decoded[folder] = verify(folder, steps)
        cache[folder] = row, a
    return cache[folder]


def canonical_prompt(s, template):
    words = s.rstrip().rstrip(".?!").lower()
    if template == "orig":
        return f"In: What action should the robot take to {words}?\nOut:"
    if template == "new":
        return f"In: Instruction: {words}\nWhat action should the robot take?\nOut:"
    raise ValueError(f"Unknown template {template}")


def boolean(x):
    require(x in ("True", "False"), f"Invalid serialized Boolean: {x}")
    return x == "True"


def summarize(rows):
    return dict(comparisons=len(rows), reference_events=sum(r["reference_success"] for r in rows),
                current_events=sum(r["current_success"] for r in rows),
                outcomes_match=sum(r["outcome_match"] for r in rows),
                steps_match=sum(r["step_count_match"] for r in rows),
                first_actions_bitwise_equal=sum(r["first_action_bitwise_equal"] for r in rows),
                all_actions_bitwise_equal=sum(r["all_actions_bitwise_equal"] for r in rows),
                exact_case_matches=sum(r["exact_case_match"] for r in rows))


def collect(study, repo, partial):
    sys.path.insert(0, str(repo))
    from template_study.verify import verify_artifacts

    conditions = checked_csv_index(read_csv(study / "supplement_ABC_conditions.csv"), ("cond_id", "task_key"))
    archived = checked_csv_index(read_csv(repo / "intent_study/analysis/episodes.csv"),
                                 ("task_id", "initial_state_index", "condition"))
    round2 = checked_csv_index(read_csv(repo / "template_study/analysis/paired_scenes.csv"),
                                ("task_id", "initial_state_index"))
    provenance = read_json(study / "provenance.json")
    freeze = study / "environment/pip-freeze.txt"
    require(freeze.is_file() and freeze.stat().st_size > 0 and len(provenance["commit"]) >= 7,
            "Missing execution version or package snapshot")
    cases = {(t, s, c): f"task{t}_state{s:02d}_{c}" for t in range(3) for s in range(10)
             for c in (GROUPS if t == 1 else GROUPS[:2])}
    root = study / "results/A"
    actual = {p.parent.name for p in root.glob("*/result.json")}
    require(actual <= set(cases.values()), "Unexpected completed A case(s)")
    require(partial or len(actual) == 80, f"Incomplete: {len(actual)}/80. No final results written.")
    pairs, episodes, cache, decoded, workers = [], [], {}, {}, []
    for (t, s, cond), name in cases.items():
        if name not in actual:
            continue
        folder = root / name
        row, a = load_case(folder, decoded, verify_artifacts, cache)
        expected = conditions[cond, TASK_KEYS[t]]
        template = "new" if cond == "A4" else "orig"
        check = dict(task_id=t, init_state_idx=s, initial_state_index=s, part="A", cond_id=cond,
                     task_key=TASK_KEYS[t], template=template, instruction=expected["instruction"],
                     full_prompt=canonical_prompt(expected["instruction"],template), commit=provenance["commit"])
        require(all(row[k] == v for k,v in check.items()) and expected["template"] == template,
                f"Unexpected condition, prompt, commit or state at {folder}")
        require(all(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k]>=0
                    for k in ("target_max_lift_cm","other_max_lift_cm"))
                and all(type(row[k]) is bool for k in ("other_on_plate","other_on_plate_final"))
                and (not row["other_on_plate_final"] or row["other_on_plate"]),
                f"Missing or invalid bowl measurements at {folder}")
        ref_folder, label = reference_for(repo, study, cond, t, s)
        ref, b = load_case(ref_folder, decoded, verify_artifacts, cache)
        ref_prompt = ref["full_prompt"] if cond == "A3" else ref["prompt"]
        require(row["full_prompt"] == ref_prompt and row["instruction"] == ref["instruction"]
                and all(row[k] == ref[k] for k in SCENE_FIELDS), f"Unmatched scenes or inputs: {folder}")
        scene = (str(t), str(s))
        selected_form = "indirect" if cond == "A2" else "direct"
        original = archived[(*scene, selected_form)]
        require(all(row[k] == original[k] for k in SCENE_FIELDS) and row["instruction"] == original["instruction"],
                f"Unmatched first-round CSV input: {folder}")
        if cond in ("A1", "A2"):
            require(ref["success"] is boolean(original["bowl_on_plate"]) and ref["steps"] == int(original["steps"])
                    and ref_prompt == original["prompt"].replace("\r\n", "\n"), f"Round 1 CSV mismatch: {folder}")
        if cond == "A4":
            require(int(round2[scene]["new_direct"]) == int(ref["success"]), f"Round 2 CSV mismatch: {folder}")
        if cond == "A3":
            require(row["worker_id"] == ref["worker_id"] and row["run_id"] != ref["run_id"],
                    f"Within-batch replicate must have a distinct run ID and the same worker: {folder}")
            workers.append(row["worker_id"])
        pair = dict(task_id=t, task_key=TASK_KEYS[t], init_state_idx=s, cond_id=cond, current_id=row["run_id"],
                    reference=label, reference_path=ref_folder.relative_to(repo).as_posix(),
                    reference_success=ref["success"], current_success=row["success"],
                    reference_steps=ref["steps"], current_steps=row["steps"],
                    outcome_match=row["success"] == ref["success"], step_count_match=row["steps"] == ref["steps"],
                    **action_comparison(a,b),
                    prompt_match=True, initial_image_match=True, initial_state_match=True,
                    runtime_differences=",".join(k for k in RUNTIME_FIELDS if row[k] != ref[k]),
                    current_first_action_hex=a[0].tobytes().hex(), reference_first_action_hex=b[0].tobytes().hex())
        pair["exact_case_match"] = pair["outcome_match"] and pair["all_actions_bitwise_equal"]
        pairs.append(pair)
        episodes.append({k:row[k] for k in ENDPOINT_FIELDS})
    require(len({r["run_id"] for r in episodes}) == len(episodes), "Duplicate recorded run IDs")
    by_cond = {c:summarize([r for r in pairs if r["cond_id"] == c]) for c in GROUPS}
    by_task = {c:{t:summarize([r for r in pairs if (r["cond_id"],r["task_id"]) == (c,t)]) for t in range(3)
                  if (t,0,c) in cases} for c in GROUPS}
    hashes = {str(r["init_state_idx"])+":"+str(r["task_id"]):
              (r["initial_image_sha256"],r["initial_sim_state_sha256"]) for r in episodes}
    if len(actual) == 80:
        require(len(hashes) == 30 and len(set(hashes.values())) == 30, "Expected 30 distinct paired scenes")
    groups = Counter(r["runtime_differences"] for r in pairs if r["runtime_differences"])
    current_files = {root / name for name in actual}
    info = dict(status="complete" if len(actual) == 80 else "partial", commit=provenance["commit"],
                pip_freeze_sha256=hashlib.sha256(freeze.read_bytes()).hexdigest(), comparisons=len(pairs),
                starts=len(hashes), by_condition=by_cond, by_task=by_task, aggregate=summarize(pairs),
                differing_runtime_fields=dict(groups), same_worker_A3_pairs=len(workers),
                video_artifacts_checked=dict(new=len(current_files), reference=len(decoded)-len(current_files),
                                             new_frames=sum(decoded[p] for p in current_files)),
                new_action_steps=sum(r["steps"] for r in episodes))
    return pairs,episodes,info


def interpretation(info):
    stats = info["by_condition"]
    complete = lambda cond: stats[cond]["exact_case_matches"] == stats[cond]["comparisons"]
    all_endpoint = all(v["outcomes_match"] == v["comparisons"] for v in stats.values())
    text = []
    if all(complete(c) for c in GROUPS):
        text += ["四组逐起点复现。所有配对的起始状态、实际提示、第一步及完整七维动作、停止步数和指定碗上盘结果均一致。对实际重复的条件，未观察到分批差异。A4 只复查了小碟旁任务的新模板直接命令，其他任务和新模板愿望句仍来自原先的分批记录。"]
        text += ["按规程，后续 B、C 可使用已匹配起点的第一轮记录作对照；C0、C4 也可直接引用 A1、A2。"]
    else:
        if all_endpoint:
            text.append("四组终点成功状态均逐起点一致，但至少一对动作轨迹或长度不同。终点判定复现，完整控制轨迹未全部逐位复现。")
        if not complete("A3"):
            text.append("A3 与同一工作进程内独立重置后运行的 A1 有差异。同批内至少存在可测的波动；这些数据无法单独定位至 4 位 GPU 推理。按规程，应为关键条件每个起点做 3 次独立重复，并按起点聚类分析。")
        elif not (complete("A1") and complete("A2")):
            text.append("A3 与 A1 在小碟旁的 10 个起点一致，A1/A2 跨批至少一组有差异。应排查运行批次、代码与依赖，保留分批局限，并将原模板与新模板对照放到同一批复跑。单次同批检验仅覆盖一个任务。")
        elif not complete("A4"):
            text.append("A1、A2 跨批及 A3 同批均逐位复现；差异出现在 A4 复查的第二轮条件。应保留该条件的分批局限，并在解释模板效应时注明差异。")
    a4=stats["A4"]
    if a4["current_events"] != a4["reference_events"]:
        text.append(f"A4 重跑得到 {a4['current_events']}/10，第二轮为 {a4['reference_events']}/10。按规程，小碟旁新模板的旧点估计未稳定复现，不宜强调原先 9/10 → 2/10 的具体幅度。")
    elif a4["outcomes_match"] != 10:
        text.append(f"A4 总数仍为 {a4['current_events']}/10，但有 {10-a4['outcomes_match']} 个起点的成败不同。相同总体次数掩盖了个体差异。")
    else:
        old_d = info["by_task"]["A1"][1]["reference_events"]
        new_d = info["by_task"]["A1"][1]["current_events"]
        text.append(f"小碟旁同批直接命令从原模板 {new_d}/10 到新模板 {a4['current_events']}/10；历史对应次数为 {old_d}/10 和 {a4['reference_events']}/10。A4 的 10 个成功/失败标签逐个与第二轮相同。")
    return text


def write_csv(path, rows):
    # Preserve actual newlines inside quoted prompts, as in the first-round exports.
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(info, pairs):
    labels=dict(A1="旧直接命令 → 本批 A1", A2="旧愿望句 → 本批 A2", A3="本批 A1 → 独立重复 A3",
                A4="第二轮小碟旁直接命令（新模板）→ 本批 A4")
    lines=["# 补充实验 A 复现核验", "", "同一冻结的 LIBERO-Spatial 检查点在第一轮的 30 个起点重新推理 80 次。B、C 两组仍待确认。", "",
           "| 对照（参照 → 本次） | 放置成功次数 | 同一成败 | 同一步数 | 首步动作逐位相同 | 整段动作逐位相同 |",
           "|---|---:|---:|---:|---:|---:|"]
    for c,g in info["by_condition"].items():
        n=g["comparisons"]
        cells=[f"{g['reference_events']}/{n} → {g['current_events']}/{n}"]+[f"{g[k]}/{n}" for k in
               ("outcomes_match","steps_match","first_actions_bitwise_equal","all_actions_bitwise_equal")]
        lines.append("| "+" | ".join([labels[c],*cells])+" |")
    lines += ["", "## 按规程判读", ""]
    for msg in interpretation(info): lines += [msg,""]
    lines += ["## 逐起点结果", "", "每格按“参照/本次”显示成功（1）或未成功（0）。等号表示整段动作逐位相同，@k 表示第 k 个模型动作首次不同或某条轨迹在此前已结束。详细类型、双方步数和首步原始字节见比较表。", "",
              "| 目标碗位置 | 起点 | A1 | A2 | A3 | A4 |", "|---|---:|---:|---:|---:|---:|"]
    index={(r["task_id"],r["init_state_idx"],r["cond_id"]):r for r in pairs}
    for t in range(3):
        for s in range(10):
            cells=[]
            for c in GROUPS:
                row=index.get((t,s,c))
                if row is None:
                    cells.append("—")
                else:
                    symbol="=" if row["all_actions_bitwise_equal"] else "@"+str(row["first_trajectory_difference_step"])
                    cells.append(f"{int(row['reference_success'])}/{int(row['current_success'])} {symbol}")
            lines.append("| "+" | ".join([TASK_NAMES[t],str(s),*cells])+" |")
    env_diffs=info["differing_runtime_fields"]
    env_text="对照记录已保存的检查点、推理源文件摘要、GPU 型号、关键库版本和种子相同。" if not env_diffs else f"记录的运行字段有差异（字段组合及配对数）：{env_diffs}。"
    lines += ["", "## 数据与可复核范围","",
              f"全部 {info['comparisons']} 对的实际提示和首帧图像、仿真物理状态摘要均与相应参照相同。核验了 80 段新视频、{info['video_artifacts_checked']['reference']} 段历史参照视频和 {info['new_action_steps']:,} 个新七维动作。动作对比使用执行前最后一步夹爪变换之后的浮点数组原始字节，步骤从第 1 个策略动作计数，不计 10 个静置动作。若共有动作完全一致而长度不同，分叉位置记为短轨迹长度加 1；该位置只有一方有动作。", "",
              f"本批代码提交 `{info['commit']}`。{env_text}本批完整依赖见 [pip freeze](../../environment/pip-freeze.txt)，与 `68c56dc` 的代码改动见 [Git 差异](../../environment/git-diff-from-68c56dc.txt)。历史逐条记录只证明其中已记录的运行字段，不能将本批的完整依赖快照视为历史快照。", "",
              "[80 条逐对比较](comparisons.csv) · [80 条新运行原始记录](episodes.csv) · [机器可读汇总](summary.json)", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--partial",action="store_true",help="Validate completed cases and print counts without final output.")
    args=parser.parse_args()
    study=args.study.resolve()
    pairs,episodes,info=collect(study,study.parent,args.partial)
    if not args.partial:
        out=study/"analysis/A"
        out.mkdir(parents=True,exist_ok=True)
        write_csv(out/"episodes.csv",episodes)
        write_csv(out/"comparisons.csv",pairs)
        (out/"summary.json").write_text(json.dumps(info,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        (out/"REPORT.md").write_text(report(info,pairs),encoding="utf-8")
    print(json.dumps(info,ensure_ascii=True,indent=2))


if __name__=="__main__":
    main()
