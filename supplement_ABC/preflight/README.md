# 补充实验开跑前的三项核对

第一轮 episodes.csv 中的原文逐字保存在 instruction 列。模型输入沿用原运行的小写、去句尾标点规则，保存在 model_instruction 列。每种历史指令的十个起点均已核对。

| 任务 | 条件 | 英文原文 |
|---|---|---|
| between_plate_ramekin | A1 | pick up the black bowl between the plate and the ramekin and place it on the plate |
| next_to_ramekin | A1 | pick up the black bowl next to the ramekin and place it on the plate |
| table_center | A1 | pick up the black bowl from table center and place it on the plate |
| between_plate_ramekin | A2 | I'd like the black bowl between the plate and the ramekin to end up on the plate. |
| next_to_ramekin | A2 | I'd like the black bowl next to the ramekin to end up on the plate. |
| table_center | A2 | I'd like the black bowl from the center of the table to end up on the plate. |
| between_plate_ramekin | B3 | pick up the black bowl next to the ramekin and place it on the plate |
| next_to_ramekin | B3 | pick up the black bowl next to the cookie box and place it on the plate |
| table_center | B3 | pick up the black bowl next to the plate and place it on the plate |
| between_plate_ramekin | C2 | make the black bowl between the plate and the ramekin end up on the plate. |
| next_to_ramekin | C2 | make the black bowl next to the ramekin end up on the plate. |
| table_center | C2 | make the black bowl from the center of the table end up on the plate. |

C2 只替换愿望句开头并删除 end up 前的 to，保留 next to 与桌子中央原愿望句中的 from the center of the table。

两只黑碗与参照物在 30 个首帧的坐标和对应状态指纹见 [逐起点位置](../scene/first_frame_bowls.csv)，各任务汇总见 [区域与距离](../scene/b3_locations.json)。三个任务目标均为 akita_black_bowl_1，B3 指向 akita_black_bowl_2。任务 0 的区域描述 next to the ramekin 在起点 1、2、8 无法用最近距离唯一指认另一只碗。

A 组 80/80 个排定条件的完整提示和历史记录完全相同。A4 使用 new，其余使用 orig。B1 的三行均保留长度为 0 的字符串，完整提示进入真实检查点的处理器后产生 [1, 14] 形状的输入 token。此检查只编码文本和一张已有首帧。

```text
In: What action should the robot take to ?
Out:
```
