# Cus100 道路模型单卡短测

在验收工作树中运行 `bash learning/resources/road.sh MODEL VIEW ...`。五种组合为 `rrnco`、`rrnco-radar` 的 `cvrp` 和 `vrptw`，以及 `matnet-radar cvrp`。脚本从 `outputs/cus100-2080ti/manifest.json` 取城市和实例。结果位于 `outputs/cus100-2080ti/road/`。修改 `ROAD_GPU_PYTHON` 和 `ROAD_GPU_PYTHONPATH` 可选用其他兼容环境。

## 输入、权重与解码

所有路线沿发表版 `shortest_distance_m` 的有向弧计里程。以每例载重容量归一化客户需求。RRNet / RRNCO+RADAR 的经纬度逐轴缩放到本例 [0,1]，作者环境对有向里程矩阵做逐例 min-max。VRPTW 将行车时间、服务时长和以班次开始为原点的时间窗统一乘以 4.6 / 班次秒数。4.6 来自作者 RMTVRPGenerator 的 max_time。MatNet 的有向矩阵除以本例最长弧。三者都保留发布的客户顺序。两个训练实例的 CUDA 输入在 `*-input.json` 中逐元素对照，回放使用原始秒和米。

RRNCO 使用作者 823d510 的 rcvrp 或 rcvrptw epoch_199。RRNCO+RADAR 使用 RADAR a259579 的相应 epoch_199。先载入作者 Lightning 检查点生成模型，随后严格校验每个策略参数的名字和形状。MatNet+RADAR 使用同一 RADAR 版本的 ACVRP checkpoint-2100.pt，严格载入 model_state_dict。完整 SHA-256 记录在回执中。各条训练线使用全新 Adam 状态，从所列作者权重开始微调。

RRNet 两个视图均用作者的 greedy_multistart，先 reset 再在完整坐标上作 dihedral8，CVRP 的原生起点计数取含仓库的 101 维 action_mask，选择器按 i % 100 + 1 给出 101 条轨迹，首客户 1 重复一次，VRPTW 有 100 个起点。每例各生成 808、800 个候选。MatNet ACVRP 的 test.py 配置 eval_type 为字面量 softma，ACVRPModel 只在值为 softmax 时采样，实际执行 argmax，100 个起点，100 个候选。每条候选的原始弧和均与模型奖励比较；十城验证全部候选都经公共物理回放，回执同时保存原生赢家是否可行、最短可行路线和时间。

## 训练路径及计时

RRNCO 使用 `real-routing-nco/configs/experiment/rrnet.yaml`。RRNCO+RADAR 使用 `RADAR/RRNCO_radar/configs/experiment/rradar_coords_mm.yaml`，默认训练配置由各自的 `configs/trainer/default.yaml` 继承。正式路径保留 RRNet.shared_step 的 env.reset、原生策略采样及多起点 rollout、CUDA 环境动作掩码、真实及归一化奖励、每例 shared baseline 的原生 calculate_loss。训练不做 dihedral8。每个微批调用作者损失与 backward，按累积次数缩放损失，Adam.step 前作全局范数 1 的梯度裁剪。作者 batch64、初始 LR 4e-4、weight_decay 1e-6，MultiStepLR 在 180、195 个作者 epoch 乘 0.1，200 个 epoch，每个作者 epoch 为 100,000 个实例。短测没有跨 epoch，不推进学习率计划。为保证实测的是数值正常的优化步，混合精度使用较低初始 GradScaler.scale 0.5；非有限梯度直接记录为失败；0.03125、全精度有另行标注的复核。

MatNet+RADAR 使用 `RADAR/Matnet_radar/acvrp/train.py` 与 `ACVRPTrainer._train_one_batch`。保留 100 起点的原生采样和环境、每例 POMO 基线、归一化里程奖励与 Adam。作者 batch64、LR 4e-4、weight_decay 1e-6，float32，无梯度裁剪，MultiStepLR milestones 2001、2101，gamma 0.1，作者 2100 个 epoch，每 epoch 为 10,000 个实例。`--mode native` 对同一对发布实例直接执行一次作者的 _train_one_batch，只把随机生成器换成发布数据，再从相同权重及采样 RNG 执行测量路径；比较所有候选动作、归一化得分、损失及更新后的全模型参数。

每档重新加载权重与优化器、重置 seed=1234，先完整更新一次，再连续计时两次。每次更新内部所有实例唯一。有效 batch64 的三步从清单的 100 份不同训练文件轮转读取。每步的 `seconds` 包含逐例 Parquet 读取、视图构造、数据变换、原生 CPU/GPU 环境交互、前向、训练时反向与 Adam、动作和得分从 GPU 传回。区间前后执行 CUDA synchronize。独立审计回放的耗时单列。训练吞吐取计时更新的原始实例总数除以其 seconds 总和。验证的 `rollout_seconds` 包含输入变换及原生推理，端到端取 `seconds + replay_seconds`。模型加载（含构造、权重校验、迁移、优化器建立和首次导入）单列。CUDA 的 allocated 和 reserved 峰值均据实保存。

## 复现命令

使用 --native-trainer 可直接在作者 ACVRPTrainer._train_one_batch 内测量所有 MatNet 训练档。其原生采样、损失、backward 都直接执行；跨微批梯度仅在有效 batch 的开始清零，在结尾平均及调用 Adam。B32×2 的推荐行使用此原生路径。

每次调用可通过 `--out` 指定不同结果文件。以下命令中的 RRNet、RADAR 默认使用同一 GPU 互斥锁。十城验证统一使用 B1，B2 对照并列。原始综合测量中 RRNet 的验证使用了较早的增强顺序，只读取其中的训练阶梯。RRNet 正式十城验证只引用带有 `augmentation_order = native reset then dihedral8` 的回执。

```bash
bash learning/resources/road.sh rrnco cvrp --batches 1 2 4 8
bash learning/resources/road.sh rrnco cvrp --mode train --batches 16 --out outputs/cus100-2080ti/road/rrnco-cvrp-larger.json
bash learning/resources/road.sh rrnco cvrp --mode train --batches 16 --accumulation 4 --out outputs/cus100-2080ti/road/rrnco-cvrp-effective64.json
bash learning/resources/road.sh rrnco cvrp --mode val --val-batch 1 --out outputs/cus100-2080ti/road/rrnco-cvrp-official-b1.json
bash learning/resources/road.sh rrnco cvrp --mode val --val-batch 2 --out outputs/cus100-2080ti/road/rrnco-cvrp-official-b2.json
bash learning/resources/road.sh rrnco cvrp --mode audit --out outputs/cus100-2080ti/road/rrnco-cvrp-input.json
bash learning/resources/road.sh matnet-radar cvrp --mode native --out outputs/cus100-2080ti/road/matnet-radar-cvrp-native.json
bash learning/resources/road.sh matnet-radar cvrp --mode train --native-trainer --batches 32 --accumulation 2 --out outputs/cus100-2080ti/road/matnet-radar-cvrp-native-effective64.json
python learning/resources/road_summary.py
```

每份 JSON 中 command 给出实际参数。替换 MODEL、VIEW 为对应条目即可重做该回执。

## RADAR 原生梯度的数值复查

`rrnco-radar-vrptw-diagnostic.json` 和上级目录的同名日志确认，FP32 的第一个 B4 rollout 在作者 decoder.py 第 198 行的 `exp` 反向传播产生 NaN。原式为 `log(exp(x)+1e-6)`。可选 `--stable-log` 只在标记的训练短测使用 `logaddexp(x, log(1e-6))`，保留层、权重、掩码、损失、数据及优化器。作者源文件、所有正式验证解码均保持原始实现。`--compare-logits` 在同一真实 rollout 的每个 x 逐值对照原始 FP32、原始 FP64 和稳定表达式，单列诊断耗时。`recommended_native` 和 `recommended_stable_log_if_approved` 分别记录原生成功的最大批量和单独标记的等价数值版本；前者在短测通过的批量仍存在换一批输入时溢出的风险。

```bash
bash learning/resources/road.sh rrnco-radar vrptw --mode train --batches 4 --repeats 0 --fp32-train --diagnose --out outputs/cus100-2080ti/road/rrnco-radar-vrptw-diagnostic.json
bash learning/resources/road.sh rrnco-radar vrptw --mode train --batches 4 --repeats 0 --fp32-train --stable-log --compare-logits --out outputs/cus100-2080ti/road/rrnco-radar-vrptw-stable-comparison.json
bash learning/resources/road.sh rrnco-radar vrptw --mode train --batches 32 --accumulation 2 --stable-log --out outputs/cus100-2080ti/road/rrnco-radar-vrptw-stable-effective64.json
```

在 VRPTW 的 B4 故障批上，独立对照 4,242,000 个真实解码值，原始 FP32 出现 2 个非有限值；稳定式全部有限。与 FP64 原公式的最大绝对误差为 6.685e-7，与原公式有限 FP32 输出的最大绝对误差为 9.537e-7。两项稳定式的 B32×2 均通过一次预热和两次完整更新。

MatNet B2 对照的 200 条采样序列完全相同，均通过物理回放。作者训练器和测量封装的 loss 同为 -11.910079956。比较 3,300,264 个参数，Adam 后有 2,276 个绝对差超过 2e-6，最大差为 7.950e-4，均方根差为 7.381e-6。原生梯度范数为 5,378.16，两个实现梯度最大绝对差为 3.052e-4。建议设置的统计优先选取直接调用原始训练函数的回执。
