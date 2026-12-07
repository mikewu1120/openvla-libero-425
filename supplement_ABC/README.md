# OpenVLA 补充复现实验

本批运行补充规程中的 A1、A2、A3、A4，共 80 条独立推理轨迹。第一轮与第二轮作为只读对照。A3 与 A1 在同一个工作进程中从同一起点独立重置、推理。每个起点完成其全部条件后才切换起点。

[开跑前的核对](preflight/README.md) · [修订后的条件表](supplement_ABC_conditions.csv) · [原始规程](inputs/supplement_ABC_protocol.md) · [全部首帧的位置](scene/first_frame_bowls.csv)

[A 组结论](analysis/A/REPORT.md) · [逐条件逐起点比较](analysis/A/comparisons.csv) · [每次仿真的记录](analysis/A/episodes.csv)

每次仿真的 7 维执行动作与视频在 `results/A/`。两只碗的最大上升高度相对十步静置后的起始高度计算，单位为厘米。`other_on_plate` 指另一只碗是否在某个动作后满足 LIBERO 的 On 谓词，`other_on_plate_final` 单独记录末步状态。第一步动作及轨迹分叉采用动作数组本身的逐位比较。

本机 PowerShell 从仓库根目录执行以下命令可检查、续跑并汇总 A 组。运行前环境记录见 `environment/pip-freeze.txt`，本批源代码提交见 `provenance.json`。

```powershell
$py = 'D:\openvla425-runtime\venv\Scripts\python.exe'
& $py -B supplement_ABC/run.py --part A --dry-run
& $py -B -u supplement_ABC/run.py --part A
& $py -B supplement_ABC/analyze_A.py
& $py -B supplement_ABC/diagnose_actions.py
& $py -B supplement_ABC/environment.py verify
```
