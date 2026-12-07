"""Describe all A pairs with divergent executed actions, on CPU.

Run this after analyze_A.py. --partial prints a live diagnostic without writing outputs.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze_A import GROUPS, action_comparison, reference_for


DOF = ("translation_x", "translation_y", "translation_z", "rotation_x", "rotation_y", "rotation_z", "gripper")


def runs(steps):
    """Format contiguous 1-based intervals, e.g. 26,28-220."""
    if not steps:
        return ""
    spans = []
    start = prev = steps[0]
    for item in steps[1:]:
        if item != prev+1:
            spans.append((start,prev))
            start = item
        prev = item
    spans.append((start,prev))
    return ",".join(str(start) if start == end else f"{start}-{end}" for start,end in spans)


def summarize_pair(current, reference):
    compare = action_comparison(current, reference)
    if compare["all_actions_bitwise_equal"]:
        return None, []
    common = min(len(current),len(reference))
    c = np.ascontiguousarray(current[:common])
    r = np.ascontiguousarray(reference[:common])
    different_values = c != r
    if c.dtype.str == r.dtype.str:
        byte_view = lambda a: a.view(np.uint8).reshape(common, 7, a.dtype.itemsize)
        different_bits = (byte_view(c) != byte_view(r)).any(axis=2)
    else:
        # Representation differs even if a numeric value is preserved across dtypes.
        different_bits = np.ones((common,7),dtype=bool)
    diff = np.abs(c.astype(np.float64)-r.astype(np.float64))
    mixed_steps = (np.flatnonzero(different_bits.any(axis=1)) + 1).tolist()
    numeric_steps = (np.flatnonzero(different_values.any(axis=1)) + 1).tolist()
    grip_steps = (np.flatnonzero(different_values[:,-1]) + 1).tolist()
    first = compare["first_shared_action_difference_step"]
    identical_after = [] if first is None else [s for s in range(first + 1, common + 1)
                                                  if not different_bits[s-1].any()]
    components = [] if first is None else np.flatnonzero(different_bits[first-1]).tolist()
    def vec(a): return json.dumps([float(v) for v in a], separators=(",", ":"))
    highest_dof = np.unravel_index(np.argmax(diff[:,:6]), (common,6))
    summary = dict(**compare, common_steps=common, current_steps=len(current), reference_steps=len(reference),
                   current_dtype=current.dtype.str,reference_dtype=reference.dtype.str,
                   first_action_reference=vec(reference[0]), first_action_current=vec(current[0]),
                   first_shared_difference_dofs=",".join(DOF[j] for j in components),
                   first_divergence_reference="" if first is None else vec(reference[first-1]),
                   first_divergence_current="" if first is None else vec(current[first-1]),
                   first_fork_max_abs_delta=None if first is None else float(diff[first-1].max()),
                   common_steps_with_bit_differences=len(mixed_steps),
                   common_steps_with_numeric_differences=len(numeric_steps),
                   shared_steps_with_bits_only=len(mixed_steps)-len(numeric_steps),
                   differing_shared_steps=runs(mixed_steps),
                   identical_action_steps_after_first_difference=runs(identical_after),
                   max_abs_by_dof=vec(diff.max(axis=0)),
                   value_mismatches_by_dof=json.dumps(different_values.sum(axis=0).tolist()),
                   max_abs_translation_rotation=float(diff[highest_dof]), max_motion_dof=DOF[highest_dof[1]],
                   max_motion_step=int(highest_dof[0])+1,
                   gripper_value_mismatches=len(grip_steps), gripper_first_value_mismatch=grip_steps[0] if grip_steps else None,
                   gripper_max_abs_delta=float(diff[:,-1].max()))
    details = []
    for s in mixed_steps + list(range(common+1, max(len(current),len(reference))+1)):
        i = s-1
        old = reference[i] if s <= len(reference) else None
        new = current[i] if s <= len(current) else None
        shared = old is not None and new is not None
        detail = dict(step=s, kind=("different_action" if shared else
            ("current_ended_first" if new is None else "reference_ended_first")),
            changed_bits=",".join(DOF[j] for j in np.flatnonzero(different_bits[i])) if shared else "",
            changed_values=",".join(DOF[j] for j in np.flatnonzero(different_values[i])) if shared else "",
            max_abs_delta=float(diff[i].max()) if shared else None)
        for j,label in enumerate(DOF):
            detail["reference_"+label] = None if old is None else float(old[j])
            detail["current_"+label] = None if new is None else float(new[j])
        details.append(detail)
    return summary, details


def write_table(path, records, columns):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]) if records else columns)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    study=args.study.resolve()
    root=study/"results/A"
    paths=list(sorted(root.glob("*/result.json")))
    if not args.partial and len(paths)!=80:
        raise ValueError(f"Expected 80 completed A results, found {len(paths)}.")
    summaries,details=[],[]
    for path in paths:
        row=json.loads(path.read_bytes())
        c,t,s=row["cond_id"],row["task_id"],row["init_state_idx"]
        if c not in GROUPS or row["status"]!="complete":
            raise ValueError(f"Unexpected case: {path}")
        other,label=reference_for(study.parent,study,c,t,s)
        old=json.loads((other/"result.json").read_bytes())
        a=np.load(path.parent/"executed_actions.npy",allow_pickle=False)
        b=np.load(other/"executed_actions.npy",allow_pickle=False)
        if a.shape!=(row["steps"],7) or b.shape!=(old["steps"],7):
            raise ValueError(f"Unexpected action shape: {path}")
        result,steps=summarize_pair(a,b)
        if result is not None:
            ids=dict(run_id=row["run_id"],cond_id=c,task_key=row["task_key"],init_state_idx=s)
            summaries.append(dict(**ids,reference=label,current_success=row["success"],reference_success=old["success"],
                                  **result))
            details.extend(dict(**ids,**step) for step in steps)
    print(json.dumps(dict(inspected=len(paths),divergent_pairs=summaries),ensure_ascii=True,indent=2))
    if not args.partial:
        out=study/"analysis/A"
        comparison_rows=list(csv.DictReader((out/"comparisons.csv").open(encoding="utf-8-sig",newline="")))
        flagged={row["current_id"] for row in comparison_rows if row["all_actions_bitwise_equal"]=="False"}
        if len(comparison_rows)!=80 or flagged != {r["run_id"] for r in summaries}:
            raise ValueError("Detailed diagnostics disagree with the independent 80-pair analysis.")
        write_table(out/"action_diagnostics.csv",summaries,["run_id","first_trajectory_difference_step"])
        write_table(out/"action_divergent_steps.csv",details,["run_id","step","changed_bits","changed_values"])
        marker="## 动作分叉与同批模板复查"
        report_path=out/"REPORT.md"
        original=report_path.read_text(encoding="utf-8").split(marker,1)[0].rstrip()
        extra=[marker,""]
        if summaries:
            extra.extend(["| 运行 | 起点 | 首次分叉步 | 共有步中数值不同 | 夹爪控制不同 |",
                          "|---|---:|---:|---:|---:|"])
            for r in summaries:
                extra.append(f"| {r['cond_id']} · {r['task_key']} | {r['init_state_idx']} | "
                             f"{r['first_trajectory_difference_step']} | {r['common_steps_with_numeric_differences']}/{r['common_steps']} | {r['gripper_value_mismatches']} 步 |")
            extra.append("")
        old_only=[]; new_only=[]; both=[]; neither=[]
        for s in range(10):
            root=study/"results/A"
            a,b=[json.loads((root/f"task1_state{s:02}_{c}"/"result.json").read_bytes()) for c in ("A1","A4")]
            if a["worker_id"] != b["worker_id"]:
                raise ValueError("A1 and A4 did not share the same worker for a task 1 start")
            bucket={(True,True):both,(True,False):old_only,(False,True):new_only,(False,False):neither}
            bucket[a["success"],b["success"]].append(s)
        ids=lambda x:", ".join(map(str,x)) if x else "无"
        extra.extend([f"小碟旁原模板 A1 与新模板 A4 在相同工作进程内独立重置和执行。仅原模板成功的起点为 {ids(old_only)}，仅新模板成功的起点为 {ids(new_only)}。两者都成功的起点为 {ids(both)}，都未成功的起点为 {ids(neither)}。","",
            "环境复查比对了历史记录中的模型、已记录的软件版本、策略源码和种子。各轮的进程重启频率与同进程内的先行条件不同。检测到的分叉本身无法证明哪项差异是原因。","",
            "[分叉轨迹诊断](action_diagnostics.csv) · [逐步动作及各维数值](action_divergent_steps.csv) · [跨批环境核查](../../environment/environment_review.md) · [历史数据完整性](verification.txt)",""])
        report_path.write_text(original+"\n\n"+"\n".join(extra),encoding="utf-8")


if __name__=="__main__":
    main()
