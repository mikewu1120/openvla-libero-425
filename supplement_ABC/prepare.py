"""Prepare and test the supplementary conditions. No weights, policy actions, or new rollouts."""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import types

from conditions import HERE, TASK_IDS, load_conditions, model_instruction


def wish_to_endpoint(wish):
    match = re.fullmatch(r"I'd like (.+) to end up on the plate([.]?)", wish, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Unexpected source wish structure: {wish}")
    return f"make {match[1]} end up on the plate{match[2]}"


def processor_check(repo, prompt):
    from PIL import Image
    import imageio.v2 as imageio
    from transformers import AutoTokenizer

    package = types.ModuleType("openvla_hf")
    package.__path__ = [str(repo / "openvla/prismatic/extern/hf")]
    sys.modules[package.__name__] = package
    module = importlib.import_module("openvla_hf.processing_prismatic")
    checkpoint = repo / "models/openvla-7b-finetuned-libero-spatial"
    processor = module.PrismaticProcessor(
        module.PrismaticImageProcessor.from_pretrained(checkpoint, local_files_only=True),
        AutoTokenizer.from_pretrained(checkpoint, local_files_only=True))
    with imageio.get_reader(str(repo / "intent_study/results/task0_state00_direct/video.mp4")) as reader:
        frame = Image.fromarray(reader.get_data(0))
    encoded = processor(prompt, frame)
    return {"raw_instruction_length": 0, "prompt": prompt, "processor_input_ids_shape": list(encoded["input_ids"].shape),
            "processor_pixels_shape": list(encoded["pixel_values"].shape), "policy_calls": 0}


def prepare(repo):
    source = HERE / "inputs/supplement_ABC_conditions.csv"
    base = repo / "intent_study/analysis/episodes.csv"
    historic = {}
    with base.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["condition"] in ("direct","indirect"):
                key = (int(row["task_id"]), int(row["initial_state_index"]), row["condition"])
                if key in historic:
                    raise ValueError(f"Duplicate historical row {key}")
                historic[key] = row
    if len(historic) != 60:
        raise ValueError("Expected the 60 original direct/wish observations.")
    phrases = json.loads((HERE / "scene/phrases.json").read_bytes())
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = list(reader.fieldnames) + ["model_instruction"]
        rows = list(reader)
    for row in rows:
        t, cid = TASK_IDS[row["task_key"]], row["cond_id"]
        form = "indirect" if cid in ("A2","C2") else "direct"
        original = historic[t,0,form]["instruction"]
        if any(historic[t,i,form]["instruction"] != original for i in range(10)):
            raise ValueError(f"Different historical wording inside task {t}, form {form}")
        if cid in ("A1","A2","A3","A4"):
            row["instruction"] = original
            row["note"] = "Verbatim archived instruction from intent_study/analysis/episodes.csv."
        elif cid == "C2":
            row["instruction"] = wish_to_endpoint(original)
            row["note"] = "Derived from archived A2: change the prefix and remove the infinitive to before end up."
        elif cid == "B3":
            if row["instruction"].count("<OTHER_BOWL_LOCATION>") != 1:
                raise ValueError(f"Missing the unique B3 placeholder at task {t}")
            row["instruction"] = row["instruction"].replace("<OTHER_BOWL_LOCATION>", phrases[str(t)])
            row["note"] = "Other-bowl phrase verified against 10 post-settle LIBERO states; see scene/."
        row["model_instruction"] = model_instruction(row["instruction"])
    out = HERE / "supplement_ABC_conditions.csv"
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    resolved = load_conditions()
    matches = {}
    for row in resolved:
        c, t = row["cond_id"], row["task_id"]
        if row["part"] != "A":
            continue
        total = 0
        for i in range(10):
            if c == "A4":
                other = json.loads((repo / f"template_study/results/task{t}_state{i:02d}_direct/result.json").read_bytes())
            else:
                other = historic[t,i,"indirect" if c == "A2" else "direct"]
            if (row["instruction"], row["full_prompt"]) != (other["instruction"],other["prompt"]):
                raise ValueError(f"Cannot reproduce raw/effective historical prompt in {c}, task {t}, start {i}")
            total += 1
        matches[f"{c}_task{t}"] = total
    blanks = [row for row in resolved if row["cond_id"] == "B1"]
    if len(blanks) != 3 or any(row["instruction"] != "" or row["full_prompt"] != "In: What action should the robot take to ?\nOut:" for row in blanks):
        raise ValueError("B1 did not survive the CSV and prompt preparation.")
    check = processor_check(repo, blanks[0]["full_prompt"])
    outdir = HERE / "preflight"
    outdir.mkdir(exist_ok=True)
    report = {"round1_source_sha256":hashlib.sha256(base.read_bytes()).hexdigest(),
              "historical_prompts_matched":matches, "counts":{p:sum(r["n_starts"] for r in resolved if r["part"]==p) for p in ("A","B","C")},
              "tasks":[{r["cond_id"]:r["instruction"] for r in resolved if r["task_id"]==t and r["cond_id"] in ("A1","A2","B3","C2")} for t in range(3)],
              "b1":check}
    (outdir / "checks.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    lines = ["# 补充实验开跑前的三项核对", "",
             "第一轮 episodes.csv 中的原文逐字保存在 instruction 列。模型输入沿用原运行的小写、去句尾标点规则，保存在 model_instruction 列。每种历史指令的十个起点均已核对。", "",
             "| 任务 | 条件 | 英文原文 |", "|---|---|---|"]
    for row in resolved:
        if row["cond_id"] in ("A1", "A2", "C2", "B3"):
            lines.append(f"| {row['task_key']} | {row['cond_id']} | {row['instruction']} |")
    lines.extend(["","C2 只替换愿望句开头并删除 end up 前的 to，保留 next to 与桌子中央原愿望句中的 from the center of the table。", "",
        "两只黑碗与参照物在 30 个首帧的坐标和对应状态指纹见 [逐起点位置](../scene/first_frame_bowls.csv)，各任务汇总见 [区域与距离](../scene/b3_locations.json)。三个任务目标均为 akita_black_bowl_1，B3 指向 akita_black_bowl_2。任务 0 的区域描述 next to the ramekin 在起点 1、2、8 无法用最近距离唯一指认另一只碗。", "",
        f"A 组 {sum(matches.values())}/80 个排定条件的完整提示和历史记录完全相同。A4 使用 new，其余使用 orig。B1 的三行均保留长度为 0 的字符串，完整提示进入真实检查点的处理器后产生 {check['processor_input_ids_shape']} 形状的输入 token。此检查只编码文本和一张已有首帧。", "",
        "```text", blanks[0]["full_prompt"], "```", ""])
    (outdir/"README.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=HERE.parent)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    prepare(args.repo.resolve())
