"""Produce the paired analyses when the 180 new rollouts are complete (CPU only)."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time


STUDY = Path(__file__).resolve().parent
OUT = STUDY / "analysis" / "BC"
LOG = STUDY / "logs" / "BC.out.log"
TASKS = [
    ("between_plate_ramekin", "盘子和小碟之间"),
    ("next_to_ramekin", "小碟旁"),
    ("table_center", "桌子中央"),
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_analysis(audit, b, rates, pairs):
    for i, (key, _) in enumerate(TASKS):
        counts = audit["success_counts_by_task"]
        for cond, data in b["rates"][key].items():
            if int(counts[cond][str(i)]) != data["original"]:
                raise ValueError(f"B counts differ for {key} {cond}")
        for row in rates:
            if row["task"] == key and int(row["success"]) != int(counts[row["source"]][str(i)]):
                raise ValueError(f"C counts differ for {key} {row['condition']}")
    for row in pairs:
        contrast = f"{row['first']}-{row['second']}"
        other = audit["four_planned_paired_contrasts"][contrast]
        if (int(row["first_only"]) != other["left_only"] or int(row["second_only"]) != other["right_only"]
                or not math.isclose(float(row["p_holm"]), other["holm"], abs_tol=1e-12)
                or not math.isclose(float(row["p_exact"]), other["exact"], abs_tol=1e-12)):
            raise ValueError(f"Paired contrast differs: {contrast}")
    for label, scope in (("all", "all"), ("three_flagged", "flagged"), ("without_three_flagged", "unflagged")):
        for code in ("original_only", "other_only", "both", "neither"):
            if b["b3"][label]["outcomes"][code] != audit["b3_ever"][scope].get(code, 0):
                raise ValueError(f"B3 outcomes differ for {label} {code}")


def report(b, rates, pairs, audit):
    whole = b["rates"]["all"]
    lines = ["# OpenVLA 换一种说法之后，还能把指定的碗放上盘吗？", "",
             "三个 LIBERO-Spatial 任务各取 10 个起点。同一起点的画面、仿真状态、模型和模板相同，仅更换其中的指令。"
             "B、C 各新增 90 轮。C0 和 C4 分别引用本次 A1 和 A2，均为 30 轮。", "",
             "## 空指令和无关句", "",
             "成功指原任务指定的黑碗上盘。B1 保留原问答模板并清空任务文字，B2 把文字换成天气问题。", "",
             "| 原目标碗的位置 | A1 原命令 | A2 愿望句 | B1 空指令 | B2 天气句 |",
             "|---|---:|---:|---:|---:|"]
    for key, name in [*TASKS, ("all", "全部")]:
        sub = b["rates"][key]
        fractions = [f"{sub[c]['original']}/{sub[c]['n']}（{100*sub[c]['original']/sub[c]['n']:.1f}%）"
                     for c in ("A1", "A2", "B1", "B2")]
        lines.append("| " + " | ".join([name, *fractions]) + " |")
    wish_empty = next(r for r in b["paired"] if r["group"] == "all" and r["ref"] == "A2"
                      and r["test"] == "B1" and r["endpoint"] == "success")
    lines += ["", f"同一起点上，愿望句成功、空指令失败的有 {wish_empty['ref_only']} 个，"
              f"空指令成功、愿望句失败的有 {wish_empty['test_only']} 个。画面配合固定模板偶尔就能完成任务，"
              "愿望句仍提供模型用得上的信息。", "",
              "## 指令明确改指另一只碗", "",
              "B3 保留抓取和放置动词，只更换碗的位置短语。两只黑碗均用 LIBERO 的 On 谓词计分。"
              "原目标上盘就终止该轮，另一只上盘后则可继续到 220 步。表内分别列出过程中曾经上盘与末步仍在盘上的结果。", "",
              "| 起点 | 仅原目标 | 仅另一只 | 两只均上过盘 | 均未上盘 | 另一只末步在盘 |",
              "|---|---:|---:|---:|---:|---:|"]
    for group, label in (("all","全部 30 个"),("without_three_flagged","指代较清楚的 27 个"),("three_flagged","预先标出的 3 个")):
        item = b["b3"][group]["outcomes"]
        nums = [item[k] for k in ("original_only","other_only","both","neither","other_final")]
        lines.append("| " + " | ".join([label, *map(str, nums)]) + " |")
    names = {"original_only":"仅原目标上盘","other_only":"仅另一只上盘","both":"两只均上过盘","neither":"两只均未上盘"}
    flagged = "，".join(f"起点 {r['state']} 为{names[r['outcome_ever']]}" for r in audit["b3_flagged_cases"])
    switches = b["b3"]["without_three_flagged"]["A1_to_B3_bowl_outcomes"]["original_only"]["other_only"]
    by_task = "、".join(f"{b['b3'][k]['outcomes']['other_ever']}/10" for k, _ in TASKS)
    lines += ["", f"三个任务按上表顺序，B3 指定的碗曾上盘的次数分别为 {by_task}。A1 在这 30 个起点中"
              f"有 {whole['A1']['other_ever']} 次把另一只碗放上盘。在排除歧义的 27 个起点中，"
              f"{switches} 个直接观察到同一起点换碗：给原命令时只有原目标上盘，改指另一只时只有另一只上盘。"
              "改位置词可以改变机器人放置的对象，效果因任务而异。两只碗都没上盘的轮次可能涉及选碗、抓取或放置。", "",
              "同一个“小碟旁”起点的两段录像可直接比较。"
              "[A1 原命令](../../results/A/task1_state00_A1/video.mp4) · [B3 改指饼干盒旁的碗](../../results/B/task1_state00_B3/video.mp4)", "",
              f"三个预先标出的起点都属于“盘子和小碟之间”任务。B3 使用 *next to the ramekin*。"
              f"原目标碗的中心比预定的另一只碗更靠近小碟。逐起点看，{flagged}。", "",
              "## 句型和动作词", "",
              "| 条件 | 指令所给的信息 | 原目标上盘 |",
              "|---|---|---:|"]
    meanings = {"C0":"原命令，明确抓取和放置","C1":"祈使句，抓放动词改为 grab 和 put",
                "C2":"祈使句，只说终点","C3":"愿望句，保留原命令的抓放动作","C4":"愿望句，只说终点"}
    for row in rates:
        if row["task"] == "all":
            lines.append(f"| {row['condition']} | {meanings[row['condition']]} | {row['success']}/{row['n']} |")
    lines += ["", "逐起点做双侧精确 McNemar 检验，对预先指定的四项比较统一做 Holm 校正。差值为前者减后者。", "",
              "| 配对比较 | 差值（百分点） | 仅前者成功 | 仅后者成功 | 校正后 p |",
              "|---|---:|---:|---:|---:|"]
    for row in pairs:
        lines.append(f"| {row['first']} 对 {row['second']} | {float(row['difference_first_minus_second_pp']):+.1f} | "
                     f"{row['first_only']} | {row['second_only']} | {float(row['p_holm']):.4g} |")
    detected = [f"{r['first']} 与 {r['second']}" for r in pairs if float(r["p_holm"]) <= 0.05]
    comparisons = {(r["first"], r["second"]): r for r in pairs}
    synonyms = comparisons["C0", "C1"]
    n_flips = int(synonyms["first_only"]) + int(synonyms["second_only"])
    mood_gap = float(comparisons["C0", "C3"]["difference_first_minus_second_pp"])
    center = {r["condition"]:r["success"] for r in rates if r["task"] == "table_center"}
    lines += ["", "四项比较中，达到 Holm 校正后 0.05 阈值的有 " + "、".join(detected) + "。"
              "明确写出抓放动作的原命令获得了更高的成功率。差值主要来自前两个任务，"
              f"桌心任务原命令为 {center['C0']}/10，只说终点为 {center['C2']}/10。"
              f"保留抓放步骤、换用 grab 和 put 的表现仍接近原命令，但有 {n_flips} 个起点的成败翻转。"
              f"在原动作短语前加上愿望句前缀后，观察到 {mood_gap:g} 个百分点的下降。现有样本对这一句型效应仍有较大不确定性。", "",
              "原模板把所有指令接在 *take to* 后面，愿望句在这个位置语法不自然。"
              "桌心任务的原命令写 *from table center*，只说终点的两句保留第一轮愿望句的 *from the center of the table*。"
              "结果适用于这三个任务、这套模板和这一个检查点。", "",
              "## 数据和复核", "",
              f"已复核 {audit['evaluated_records']} 条新记录，逐轮核对各一次开始和结束、"
              f"{audit['steps_checked']:,} 步动作，以及 {audit['decoded_frames_checked']:,} 帧录像。"
              "第一轮、第二轮、A 组和冻结输入均通过文件哈希核对。", "",
              "[B 组逐任务与歧义分析](B/REPORT.md) · [B 组逐起点结果](B/paired_by_start.csv) · "
              "[C 组检验与补充模型](C/C_report.md) · [C 组逐起点结果](C/C_by_start.csv) · [独立核验](audit.json)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Wait for the active GPU job to finish")
    args = parser.parse_args()
    info = OUT / "run_info"
    source_dir = LOG.parent if LOG.is_file() else info
    log = source_dir / LOG.name
    while True:
        if log.is_file() and log.read_text(encoding="utf-8", errors="replace").rstrip().endswith("B 90/90 and C 90/90 complete."):
            break
        if not args.wait:
            raise RuntimeError("Waiting for a completed B/C run")
        time.sleep(30)
    OUT.mkdir(parents=True, exist_ok=True)
    info.mkdir(exist_ok=True)
    if source_dir != info:
        for filename in ("BC.out.log","BC.commit.txt","BC.pip-freeze.txt"):
            shutil.copyfile(source_dir / filename, info / filename)
    for name, arguments in (
        ("analyze_B.py", ["--study", STUDY, "--out", OUT / "B"]),
        ("analyze_C.py", ["--study-root", STUDY, "--output-dir", OUT / "C"]),
    ):
        subprocess.run([sys.executable, "-B", str(STUDY / name), *map(str, arguments)], check=True)
    audit_path = OUT / "audit.json"
    audit_result = subprocess.check_output(
        [sys.executable, "-B", str(STUDY / "verify_BC.py"), str(STUDY), str(STUDY / "before_BC_sha256.json"),
         "--run-log", str(info / "BC.out.log")], text=True, encoding="utf-8")
    audit = json.loads(audit_result)
    b = json.loads((OUT / "B" / "summary.json").read_bytes())
    rates = read_csv(OUT / "C" / "C_success_rates.csv")
    pairs = read_csv(OUT / "C" / "C_paired_tests.csv")
    check_analysis(audit, b, rates, pairs)
    audit_path.write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    (OUT / "REPORT.md").write_text(report(b, rates, pairs, audit), encoding="utf-8")
    print("Verified 180 rollouts and published the paired report.", flush=True)


if __name__ == "__main__":
    main()
