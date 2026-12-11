# Q1 足球 BC 基线结果 — 2026-12-04

已完成实际 CPU 训练与闭环评估；本次没有证据支持性能提升，保留原学生策略。没有将 BC 训练权重替换原模型。

## 环境与兼容性检查

- 项目：`/home/jerry/桌面/Final Project/q1_soccer_v1`。Conda：`/home/jerry/miniconda3/envs/env_q1`。
- Python 3.11.18、PyTorch 2.9.0+cu128、MuJoCo 3.17.0；CUDA 不可用，CPU 线程 2。
- 修复两个入口脚本的源码定位：此前 env_q1 默认导入另一个副本 q1_soccer_official_linux；现在显式使用入口脚本所在仓库的 shared/supermimic。
- VisionPolicy 严格加载 actor；50×79 历史最新帧在前，预测 22 维 raw_actions。运行时顺序为动作裁剪、关节目标裁剪、力矩限制。
- 检查点保持 primebot_supermimic_soccer_v1 格式，附 BC 方法和来源配置。
- 训练损失只读取足球轨迹的 observation/history/raw_actions，没有把舞蹈动捕作为足球示范。现有 reference 评估重置仍沿用原运行时的姿态参考机制，未改变重置分布。

## 数据完整性检查

- 全部 213 个 NPZ 文件 SHA256、数组字段/形状/有限性、时间、终止标签、完整回合边界、元数据和索引一致性通过。
- 92,757 条转移：train 68,610 / validation 6,244 / test 17,903；完整回合数 152 / 22 / 39。种子与回合 ID 无重复。
- 配置、场景 XML 哈希与采集记录一致；采集记录列出的 9 个运行源码文件哈希全部一致。所有帧的因果历史和 raw→执行动作→受限 PD 目标转换通过。
- 原模型及索引 SHA256 保持一致，原数据未写入。

## 连续运球示范检查

- 仅用训练+验证的 174 个回合做内容分析：173 回合只有 1 次触球段，1 回合有 2 次；没有符合本次连续运球代理条件的回合。
- 代理条件：2 秒内机器人与球 XY 距离始终≤1m、球速始终≤2m/s、向球门推进≥1m、至少3个间隔>0.1秒的触球段。该阈值用于探索性诊断，非验证过的运球标注；未把进球等同连续运球。
- 检查结果说明当前示范主要覆盖接近球/单次踢射，不能据此声称连续运球示范充足。

## BC 训练检查

- Adam / MSE / lr=1e-5 / batch=256 / seed=42 / CPU threads=2；保留原脚本 gradient clipping=1 和 patience=8。
- 先独立试跑 1 epoch，再从同一原学生模型按相同随机种子启动最多30 epoch 的正式基线。前1 epoch 指标完全复现；正式运行8 epoch后早停，并非续训到9 epoch。
- 初始验证 MSE 8.33998e-10；epoch1 5.22432e-8；epoch8 4.26720e-7；最优仍为 epoch0。
- 原学生与采集教师参数最大差约2.999e-7；对这批教师动作已有极小误差，同一示范上的拟合空间很小。
- 正式训练耗时约98秒（含初始验证，不含模拟评估）。initial.pt 与 best_mse.pt 的 actor 张量逐项完全相同。

## 验证集与固定候选评估

| 模型/场景 | 回合 | goal | fall | out | timeout | verified_success | 运球代理回合 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 初始模型（验证） | 22 | 21 | 0 | 0 | 1 | 21 | 0 |
| 1 epoch（验证） | 22 | 21 | 0 | 0 | 1 | 21 | 0 |
| best_mse / epoch 0（验证） | 22 | 21 | 0 | 0 | 1 | 21 | 0 |
| 8 epochs（验证） | 22 | 20 | 0 | 1 | 1 | 20 | 0 |
| 固定模型（历史测试） | 39 | 37 | 0 | 2 | 0 | 37 | 0 |
| 固定模型（全新同分布场景） | 40 | 36 | 3 | 1 | 0 | 36 | 0 |

- goal 按原生 termination==goal 统计；另用 EpisodeBuilder 的真实脚球接触、触球后≥0.1m向球门推进、≥1秒恢复及无跌倒规则统计 verified_success，两者分别保存在 JSON。
- 评估器新增记录回调在一个完整回合上与原无回调执行结果完全一致（终止原因、步数、最终 qpos/qvel逐项相同）。代理指标做了合成正/反例检查。
- 验证集逐种子比较：{"1 epoch（验证）": {"improved": [], "regressed": []}, "8 epochs（验证）": {"improved": [], "regressed": [100406]}}。
- 在历史测试和全新场景运行前，将 epoch0 作为固定候选写入 selection.json；测试和新场景结果未用于选择权重。
- best_mse 等于初始 actor，故测试/新场景只运行这一个固定模型，没有重复运行相同权重或把相同结果称为 BC 改善。
- 全新场景固定40回合、种子起点2026120400、25/25/50初始场景组合，不按教师成功筛选，排除原数据种子。这是未见种子的同分布检验，尚非摩擦/球质量/光学扰动等分布外检验。

## 下一步决定

优先补充真正的足球连续运球专家数据，再重复 BC；暂不进入 DAgger。当前学生已非常接近现有教师，而教师示范几乎全是单次踢射，重复采集同类成功进球或用同一教师做 DAgger 都不能自动补齐连续控球行为。

补采应由能连续控球的专家控制器或人工遥操作提供：覆盖慢推、重复触球、转向、控球后射门，以及失球后的重新接近。保存同样的 raw/执行动作和因果历史；单独记录控球持续时间、触球次数、近球距离、受控推进距离。按完整场景先划分 train/validation/test，并另留新场景评估集。只有专家在偏离状态也能给出有效足球纠正动作时，再考虑 DAgger。

## 限制

历史公共数据的物理回放偏差尚未解决。本次对当前受限目标数据做的完整性与语义检查不等于修复公共数据回放问题。旧数据目录中原有物理回放报告仅覆盖一个回合。本次未宣称全数据物理可精确回放。

旧39个测试种子此前已曝光；本次40个新场景结果也应作为本次报告的已用评估数据保存，不再用于后续调参。连续运球代理未标定，不能替代人工检查和明确的任务成功标准。

## 产物与复现

- `../bc-audit-20261204/dataset_audit_final.json`：完整审查。
- `../bc-soccer-20261204-pilot/`：1 epoch模型、验证、回调一致性检查、与教师参数比较。
- 当前目录：config.json、metrics.jsonl、training.log、initial.pt、best_mse.pt、last.pt、selection.json、各闭环评估JSON、summary.json、source_snapshot/。

```bash
cd "/home/jerry/桌面/Final Project/q1_soccer_v1"
PY=/home/jerry/miniconda3/envs/env_q1/bin/python
$PY tools/train_bc.py --init logs/q1-robot-supermimic-20261127-200238/last.pt --output logs/bc-soccer-NEW --epochs 30 --batch-size 256 --lr 1e-5 --threads 2
# 先改为 --epochs 1 和另一个新输出目录进行试跑。
$PY tools/evaluate_migrated_student.py --checkpoint logs/bc-soccer-NEW/best_mse.pt --split validation --expected-episodes 22 --threads 2 --output logs/bc-soccer-NEW/validation.json
```
