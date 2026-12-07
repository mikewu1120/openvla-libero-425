# 补充实验 A–C：指令清单与运行规程

这份规程对应进度报告的三个必做补充实验，共 260 轮仿真，约为前两轮总量（180 轮）的 1.4 倍。每个条件的英文原文都在 `supplement_ABC_conditions.csv` 里，可以直接由程序读取。

## 0. 共同设置

除了指令，其他设置都与第一轮相同：

- 模型、4 位推理、220 步上限、贪心解码和图像预处理都不改。
- 三个任务各用第一轮的同 10 个初始状态编号，共 30 个起点。
- **A、B、C 用同一个代码版本，在同一批里跑完。** 按"起点 → 条件"的顺序交错，不要跑完一个条件再换下一个。开跑前记下 commit hash 和 `pip freeze`。
- 指令全部小写，和 OpenVLA 的 LIBERO 评测保持一致。
- **先跑 A。** A 的结果决定 B 和 C 能不能直接和第一轮数据配对。

**模板**

| 代号 | 送进模型的文本 |
|---|---|
| `orig` | `In: What action should the robot take to {instruction}?\nOut:` |
| `new` | `In: Instruction: {instruction}\nWhat action should the robot take?\nOut:` |

只有 A4 用 `new`，其余条件都用 `orig`。

**指代短语 {REF}**：所有新写法都原样保留训练原句里的指代短语，只改动作和句型部分。

| 任务 | task_key | {REF} |
|---|---|---|
| 盘子和小碟之间 | `between_plate_ramekin` | `the black bowl between the plate and the ramekin` |
| 小碟旁边 | `next_to_ramekin` | `the black bowl next to the ramekin` |
| 桌子中央 | `table_center` | `the black bowl from table center` |

上表按 LIBERO-Spatial 的原始任务字符串写成。如果和代码里的 `task.language` 不一致，以代码为准。

---

## A. 复现检查（80 轮）

| 代号 | 内容 | 任务 | 轮数 |
|---|---|---|---|
| A1 | 原模板＋第一轮的直接命令（逐字复制第一轮的字符串） | 3 个 | 30 |
| A2 | 原模板＋第一轮的愿望句（逐字复制第一轮的字符串） | 3 个 | 30 |
| A3 | 在同一批里把 A1 再跑一次 | 小碟旁边 | 10 |
| A4 | 新模板＋直接命令，复查第二轮的 9/10 → 2/10 | 小碟旁边 | 10 |

比较方法：逐个起点比较 A1/A2 与第一轮的 `episodes.csv`、A3 与 A1、A4 与第二轮。如果记录了每步动作，再看两点：第一步的 7 维动作是否逐位相同，以及轨迹从第几步开始分叉。

**判读**

| 结果 | 含义 | 下一步 |
|---|---|---|
| 全部逐起点一致 | 推理和仿真是确定的，分批没有影响 | 删去报告里"分批运行"这条局限；实验二的差异可归于模板；B、C 可与第一轮数据配对 |
| A3 与 A1 不一致 | 同一批内就有随机性，多半来自 4 位 GPU 推理 | 关键条件每个起点跑 3 次，分析时把起点当作聚类 |
| A3 与 A1 一致，但 A1/A2 与第一轮不一致 | 两批之间代码或环境变了 | 查 `git diff 68c56dc..HEAD` 和依赖版本；实验二要和原模板放在同一批重跑 |
| A4 不再是 2/10 | 第二轮那次大跌不稳定 | 报告里不要强调这个分任务结果 |

---

## B. 地板对照（90 轮）

| 代号 | 指令 | 轮数 |
|---|---|---|
| B1 | 空字符串，即 `...take to ?\nOut:` | 30 |
| B2 | `what is the weather like today`（和任务没有任何词重叠） | 30 |
| B3 | `pick up the black bowl <另一只碗的位置> and place it on the plate` | 30 |

**B3 的填法**

1. 每个场景里都有两只黑碗。目标碗是 BDDL goal 里写的那只，一般是 `akita_black_bowl_1`，请先核对。
2. 读首帧里另一只碗的位置，从其他 LIBERO-Spatial 任务用过的指代短语里挑一个来描述它，例如 on the cookie box、next to the cookie box、on the ramekin、next to the plate、on the stove、on the wooden cabinet、in the top drawer of the wooden cabinet。
3. 同一个任务的 10 个起点之间只有小幅扰动，通常用同一个短语即可，但要逐个确认。

这样 B3 只换了指代短语，句子框架和原句完全相同。

**B3 还要多记一个结果：另一只碗有没有被放上盘子。** LIBERO 自带的成功判定只看目标碗，所以要对另一只碗单独做 On 检查。可以用判定成功时的同一个谓词，也可以用位置阈值近似。

**判读**

| 结果 | 含义 |
|---|---|
| B1 接近直接命令的水平 | 模型主要靠画面完成任务。愿望句的 43% 是主动干扰了默认行为，不是信息不足 |
| B1 在 40% 上下 | 对模型来说，愿望句约等于没给指令 |
| B1 接近 0 | 模型确实依赖语言，愿望句传达了一部分信息 |
| B3 多数仍把原目标碗放上盘子 | 指代短语基本没被用来选碗 |
| B3 多数把指定的另一只碗放上去 | 指代短语确实在起作用 |

---

## C. 拆开句型与动作信息（90 轮）

|  | 含"拿起……放到" | 只给终点 |
|---|---|---|
| **祈使** | C0 = 原句（取自 A1） | **C2**：`make {REF} end up on the plate` |
| **愿望** | **C3**：`i'd like you to pick up {REF} and place it on the plate` | C4 = 第一轮愿望句（取自 A2） |

另加一个改写对照 **C1**：`grab {REF} and put it onto the plate`。它是祈使句，也含动作，但和原句没有共同的动词短语。

C0 和 C4 直接用 A 的数据，只有 C1、C2、C3 需要新跑，每个 30 轮。

**C2 的写法。** 它必须由第一轮的愿望句逐字改出来：把 `i'd like ` 换成 `make `，再删掉 `to `。这样 C2 和愿望句只差这两处，对比最干净。如果第一轮各任务的愿望句写法不同，就按这条规则分别从原文改。

**四个预先设定的比较**（逐起点配对，精确 McNemar 检验，Holm 校正）

1. C0 vs C3：句型的作用（两者都含原句）。
2. C2 vs C4：句型的作用（两者都只给终点）。注意，在原模板里愿望句接在 `to` 后面必然不通顺，所以这一对同时也在比较通顺与否。
3. C0 vs C2：动作信息的作用（两者都是祈使句）。
4. C0 vs C1：是不是原句（两者都是祈使句，也都含动作）。

**补充模型**：用 C0、C2、C3、C4 四格数据拟合

```r
glmer(success ~ mood * action + task + (1 | start_id), family = binomial)
```

如果某些起点在所有条件下全成功或全失败，导致完全分离，就改用按起点分层的条件 logistic 回归（`survival::clogit`），或者只报告 McNemar 的结果。

**判读**

| 结果模式 | 支持的解释 |
|---|---|
| C3 ≈ C0，C1 明显低于 C0 | 模型在匹配训练原句的子串，与句型无关 |
| C3 明显低于 C0，C2 ≈ C0 | 愿望句型本身有害 |
| C1 ≈ C0、C3 ≈ C0，C2 和 C4 都偏低 | 关键在"抓取并放置"的动作信息，不在原句，也不在句型 |

每格只有 30 个起点，大约只能可靠地检出 25 个百分点以上的差异。更小的差异应写成"未检出"，不要写成"没有差别"。

---

## 每轮要记录的字段

```
run_id, part, cond_id, task_key, init_state_idx, template,
instruction（原文）, full_prompt,
success（目标碗上盘，与前两轮同口径）, steps,
target_max_lift_cm, other_max_lift_cm, other_on_plate, commit
```

另外，把每轮的逐步动作存成 `.npy`。`target_max_lift_cm`、`other_max_lift_cm`、`other_on_plate` 三个字段也可以直接拿来做失败阶段漏斗（实验 E）。

## 读取条件表

```python
import pandas as pd

TEMPLATES = {
    "orig": "In: What action should the robot take to {instruction}?\nOut:",
    "new":  "In: Instruction: {instruction}\nWhat action should the robot take?\nOut:",
}

# keep_default_na=False：否则 B1 的空指令会被读成 NaN
conds = pd.read_csv("supplement_ABC_conditions.csv", keep_default_na=False)
assert not conds["instruction"].str.contains("<").any(), "先填好 B3 里另一只碗的位置"

conds["prompt"] = [
    TEMPLATES[t].format(instruction=s.lower())
    for t, s in zip(conds["template"], conds["instruction"])
]
```

如果你们的代码是在内部用 `task_label` 拼模板，就把 `instruction` 列当作 `task_label` 传进去，`template` 列用来切换 `orig` 和 `new`。
