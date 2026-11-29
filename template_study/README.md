# OpenVLA 的指令差距会随提示模板改变吗？

上一次实验里，指定的黑碗被放到盘子上的次数是直接命令 25/30、愿望句 13/30。新实验检验这 40 个百分点的差距，在把用户原话和模型要回答的问题分开后有多大变化。它使用已经在本机跑过的同一个 LIBERO-Spatial 模型。

[实验结果和图表](analysis/README.md) · [30 个起点的配对数据](analysis/paired_scenes.csv) · [上一轮 12 对分歧轨迹的失败阶段](../intent_study/failure_analysis/README.md)

## 实验设计

| 给模型的输入形式 | 直接命令 | 愿望句 |
|---|---:|---:|
| 原模板，把用户原话接在 `What action should the robot take to` 后面 | 已有 25/30 | 已有 13/30 |
| 新模板，把用户原话写在独立的 `Instruction` 一行，再问机器人该做什么 | 新跑 30 次 | 新跑 30 次 |

以下是同一条愿望句在两种模板中的实际格式，例子取自小碟旁边的黑碗。保留此前的小写和去句末标点规则。模型收到的完整文本也写入每条记录。

原模板：

```text
In: What action should the robot take to i'd like the black bowl next to the ramekin to end up on the plate?
Out:
```

新模板：

```text
In: Instruction: i'd like the black bowl next to the ramekin to end up on the plate
What action should the robot take?
Out:
```

三个任务各用十个起点。每个起点都有四个观测值，其中两条来自前一次实验，两条新跑。新旧实验使用同一个冻结模型、图像预处理、初始场景和最多 220 个动作。每次测量都以仿真首次记录到指定黑碗放上盘子为准。只有相同起始画面和仿真状态的轨迹才参与配对。

## 在这台电脑上运行

双击本目录下的 `run_and_analyze.cmd` 可运行新增的 60 条并汇总。脚本使用已经装好的 5070 Ti 环境。结果写入本目录的 `results/` 和 `analysis/`。如果中断，再打开同一个脚本即可继续。开始前也可在仓库根目录用 PowerShell 先查看计划或只跑第一对：

```powershell
$py = 'D:\openvla425-runtime\venv\Scripts\python.exe'
& $py template_study/run.py --dry-run
& $py template_study/run.py --limit 2
```

如果使用命令行跑完整实验：

```powershell
& $py template_study/run.py
& $py template_study/design.py --analyze
& $py template_study/report.py
```

跑完后，`analysis/summary.json` 给出四格结果和配对区间，`analysis/paired_scenes.csv` 每一行对应同一起点的四个结果，`results/` 保存每次的录像、动作和完整提示。

## 预先确定的比较

1. 分别计算两个模板中直接命令和愿望句的成功次数及成功率。
2. 在每个起点上计算 `(新愿望句 − 新直接命令) − (旧愿望句 − 旧直接命令)`，对 30 个起点取平均。正值表示直接命令原有的优势缩小。95% 区间在每个任务的十个起点内进行 5,000 次配对 bootstrap，同时保留四个条件的对应关系。
3. 分开报告愿望句和直接命令自身的变化，以及三个任务各自的结果。如果两种指令都表现变差，直接命令下降得更多也会缩小差距。看到差距缩小时，先读四格的原始成功次数，再解释原因。

这套对照能说明这两种措辞对模板的敏感程度。新模板还改变了模型熟悉的输入格式，原有两句在 `pick up … and place` 与 `end up` 的动作信息上也有差异。这些因素限制了结论能推广到哪些句型。
