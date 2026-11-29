# A 组跨批次复现的环境核查

比较第一轮、第二轮的历史记录与 A 组开跑前冻结的版本。下列路径均从仓库根目录起算。

| 核查项 | 核查结果 | 证据位置 |
|---|---|---|
| 仓库变更 | 从 `68c56dc` 到补充实验源码提交 `5f56ae3`，仅新增 `supplement_ABC/` 下的文件。原推理入口、前两轮脚本和两个子模块指针均无已提交变更。 | `supplement_ABC/environment/git-diff-from-68c56dc.txt` |
| 模型和设备 | 均为 `openvla/openvla-7b-finetuned-libero-spatial`，修订 `962318c`，RTX 5070 Ti，4 位 NF4 加载。A 组逐起点核对原策略源码哈希、起始仿真状态和起始画面。 | `intent_study/analysis/audit.json`、`template_study/analysis/audit.json`、`supplement_ABC/provenance.json` |
| 已记录的依赖 | 原轨迹逐次记录的五个版本和本轮均相同：torch 2.7.1+cu128、transformers 4.40.1、bitsandbytes 0.48.2、robosuite 1.4.1、mujoco 3.1.6。原安装清单中 22 个显式固定版本与本轮实际 freeze 的对应条目也全部一致。 | `intent_study/requirements-5070ti.txt`、`intent_study/results/*/result.json`、`supplement_ABC/environment/pip-freeze.txt` |
| 子模块与本机补丁 | LIBERO 指针为 `8f1084e`，OpenVLA 指针为 `c8f03f4`。当前 LIBERO 工作树只有 Windows reset 循环删除两行的本机修正。第一轮安装说明也载明使用该修正。 | `supplement_ABC/environment/git-before-commit.txt`、`intent_study/WINDOWS.md`、`apply_windows_fixes.py` |
| 推理与仿真设置 | 两轮相关代码均设置模型种子 7、环境种子 0、10 步稳定、动作上限 220、单 CPU 线程（torch）、确定性 cuDNN 和禁用其 benchmark。共用图像预处理、动作反归一化和夹爪转换，使用贪心解码。 | `run_libero_4080.py`、`intent_study/run.py`、`template_study/run.py`、`supplement_ABC/run.py` |

**已知运行顺序差异。** 第一轮每 5 条轨迹重启一次子进程，第二轮每 6 条重启，A 组每 2 个完整起点重启。小碟旁黑碗任务每个起点在 A 组按 A1、A2、A3、A4 的顺序执行。A1 和 A3 总在同一模型进程中分别重置、分别推理。补充运行器另行读取两只碗的高度和另一只碗的 On 谓词以记录结果。进程内的前序推理历史有差异，现有记录无法量化该差异的影响。

**一个可定位的分叉。** 小碟旁黑碗的起点 08、愿望句，两批都运行 220 步并且没有命中目标。第一步到第 25 步的已执行动作字节完全一致。第 26 步只有动作的第三个分量不同，第一轮为 −0.1493172283，A2 为 −0.1713130266。220 步中有 194 步的动作字节不同。可对照 `intent_study/results/task1_state08_indirect/executed_actions.npy` 和 `supplement_ABC/results/A/task1_state08_A2/executed_actions.npy`。

**能得出的判断。** A 组记录了完整依赖快照和驱动 610.88，第一轮归档中没有可对照的完整 freeze 和驱动快照。保存的量化动作及录像也无法还原每一步预处理前后的精确像素、策略输出分数或运行的 GPU 内核。这个案例的终点可复现，动作轨迹存在已测到的跨批差异。现有证据不足以锁定某个软件改动、4 位推理或仿真过程为其原因。
