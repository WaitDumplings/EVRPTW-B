# POMO、RF-TE 的正式路径

POMO 采用作者 n100 策略和 Adam，初始学习率 1e-4，权重衰减 1e-6。RF-TE 使用作者 RF transformer 100、Adam 3e-4、权重衰减 1e-6、梯度范数裁剪 1 和 FP16 混合精度，GradScaler 初值为 128。正式每次验证采用 100 个起点、8 个 dihedral 增广的原生贪心，训练每个原始实例 100 个采样起点、一次呈现。每项每遍使用清单里的 10,000 个原始实例。POMO 每次更新 64 例，末次 16 例，共 157 步。RF 为 128×2；每遍的末次更新仅处理剩余 16 例，合计 40 步。RF 的指数奖励归一化按微批更新，损失按各微批实际例数相对于有效批的占比回传。

作者 MultiStepLR 按完整 30 遍的实际更新编号配置，gamma 均为 0.1。POMO 作者训练总长 8,100 遍，在第 8,001 与 8,051 遍训练前衰减。将两段前已完成的 8,000、8,050 遍按比例映射到 4,710 次更新，向上取整，在第 4,652、4,681 个 optimizer.step 后衰减。RF 作者训练 300 遍、里程碑为 270 与 295；映射到 1,200 次更新，在第 1,080 和 1,180 步之后衰减。

底层模型、输入掩码、真实行驶秒、容量、距离奖励和公共回放复用上轮实现。本轮将起点与客户数设为显式参数，在正式 Cus100 下保持 100；Cus500 原生组为 500。全体候选在原始矩阵及物理量上校验，最终选中路线再经共享回放器。正式快照保存策略、Adam、完整更新计数、MultiStepLR，以及 RF 的 GradScaler 与各视图 EMA 数值、t 和 alpha；worker 保存 Python、NumPy、Torch CPU 和 CUDA 的 RNG。

在仓库根目录可用原机环境复跑单卡 Cus500 探针，配置及逐步诊断见每项 JSON 的 command 字段。正式队列选择环境时，仅使用 pr_env.sh，其 CUDA 设备由 worker 的卡绑定传入。

```bash
bash learning/resources/gpu.sh bash learning/campaign/pr_env.sh pomo-cvrp learning/campaign/pr_probe.py pomo-cvrp
bash learning/resources/gpu.sh bash learning/campaign/pr_env.sh rf-cvrp learning/campaign/pr_probe.py rf-cvrp
bash learning/resources/gpu.sh bash learning/campaign/pr_env.sh rf-vrptw learning/campaign/pr_probe.py rf-vrptw
```

Cus500 原生每例 500 起点及 8 个验证增广。三个模型在相同十城各 40,000/40,000 个推理候选通过物理检查。完整训练更新和显存数据含读入、数据转换、同步 CUDA、求梯度、更新、CPU 候选检查和赢家回放。POMO B1 运行成功，训练吞吐 0.850 例/秒，B2 解码显存不足。RF-TE CVRP 和 VRPTW 均推荐 B4，分别为 3.024 与 2.315 例/秒。CVRP 的保留显存达 8,746 MiB，VRPTW 的 B8 解码显存不足。

## 确定性与正式配置预检

在同机普通 CUDA 算法下，POMO 保存后重跑下一批得到相同动作、损失与里程，但并行反传浮点求和次序导致次步最大参数差 1.6591e-4。正式 POMO/RF 在启动前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，启用 `torch.use_deterministic_algorithms(True)`。实际 Cus500 恢复对照在 32 起点诊断配置下检验一次保存、重建模型并执行下一次完整更新，两类模型的恢复后下一批动作对应的奖励、损失、梯度、逐参数结果及调度器状态完全一致；RF 的 2+1 不等长累积、AMP scaler 与每视图 EMA 同时恢复。

在正式的 Cus100 有效批上另预热一轮，以下为随后一轮的真实更新，状态丢弃。与上轮标准内核时钟使用的实例清单不同，时间差包含输入分布。

| 模型 | 单卡设置 | 更新 s | 实例/s | 峰分配/预留 MiB |
|---|---|---:|---:|---:|
| pomo-cvrp | 64 × 1 | 1.083 | 59.11 | 6682/7048 |
| rf-cvrp | 128 × 2 | 2.454 | 104.33 | 4393/6068 |
| rf-vrptw | 128 × 2 | 3.132 | 81.73 | 4358/4814 |

恢复证据和每个正式批的完整更新、验证、CUDA 环境见 `outputs/campaign-v1/provenance/resume-*.json` 与 `formal-preflight-*.json`。
