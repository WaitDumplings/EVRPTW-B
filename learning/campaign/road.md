# RRNCO、RRNCO+RADAR、MatNet+RADAR 的正式训练和 Cus500 测量

每个模型在独立的持久 Python 进程中导入对应作者仓库。CUDA 运行使用 Torch 2.7.0+cu126 和 RL4CO 0.6.0。已验收的作者策略、公共有向道路矩阵、VRPTW 班次映射、载重和物理回放直接来自 [上一轮 GPU 道路接口](../resources/road.md)。本次的 [训练适配器](road.py) 提供完整更新、验证、状态保存和恢复接口。单份运行配置含权重文件及 SHA、学习率、优化器、解码方式和精度。正式作业使用训练 seed 1234 和验证基础 seed 5678。

| 模型、视图 | 原生起点和增广 | 作者来源 | Cus100 微调 |
|---|---|---|---|
| RRNCO，CVRP / VRPTW | C 为 101 条首客户轨迹，TW 为 100。验证各自做 8 个 dihedral 增广，训练采用未增广实例 | real-routing-nco 的 RRNet，各场景对应 epoch 199 策略 | Adam 4e-4，wd 1e-6，批 16×4，混合精度、梯度裁剪 1，GradScaler 初值 .5 |
| RRNCO+RADAR，CVRP / VRPTW | 与 RRNet 相同 | RADAR 仓库 RRNCO_radar，各场景 epoch 199 | Adam 同上，批 32×2。训练沿用已核验的 logaddexp 等价公式；验证在同一个参数对象上重新绑定作者原生解码 |
| MatNet+RADAR，CVRP | 100 条 POMO 轨迹，验证 argmax，无增广 | Matnet_radar/acvrp 的 ACVRPTrainer._train_one_batch 和 epoch 2100 策略 | 作者完整训练方法，Adam 4e-4，wd 1e-6，批 32×2，FP32 |

30 遍的学习率调度在创建 Adam 时配置。RRNet 两族将作者 200 轮中的 180、195 按最近整数折算到 27、29；MatNet 将 2100 轮的 2001、2101 折算到 29、30。每个里程碑结束后乘以 0.1，下一遍按新学习率更新。完整批 64，10,000 例末尾的 16 例以真实大小单独更新；累积时对实际相同大小的微批平均。参与固定 300 例选模的路线均用原始物理矩阵回放。

CUDA 默认重复索引梯度归约可使相同随机状态和相同损失的反向产生微小差异。正式入口启用 torch 确定性算法，在创建模型前设定 CUBLAS_WORKSPACE_CONFIG=:4096:8。持久状态保留策略、Adam 一阶/二阶矩和步数、LR 调度器及 GradScaler；通用 worker 另存 CPU、GPU、NumPy 与 Python 随机状态、曝光游标及验证进度。实测的 [独立续跑对照](../../outputs/campaign-v1/provenance/road-resume/) 先执行推荐的完整 64 个实例更新，再保存、重新构造模型、恢复状态，检查下一批 16 个真实实例的损失、梯度范数、参数及耗时。

Cus500 每个测量档均从同一权重初始化，一次预热及随后两次完整更新。单实例推理核对全部候选；训练核对全部候选道路成本并回放每个实例的优胜路线。单机探针由 GPU 1 的排他锁串行执行。RRNet 的原生 CVRP 501 个起点涵盖 500 个不同首客户，首客户 1 重复；VRPTW 和 MatNet 原生为 500 个起点。VRPTW 另测八个增广逐一上卡，保留全部 4,000 个候选。梯度非有限和显存不足分别保存实际堆栈。B1 成功预热、后续样本因 OOM 失败的设置会保留现场，并排除其稳定吞吐。报告中“吞吐偏低”对应推荐设置每秒少于一个原始 Cus500 实例。

```bash
python learning/campaign/road_probe.py rrnco-radar-vrptw
python learning/campaign/road_report.py
```

额外的分增广、降低 AMP scale、FP32 及 B2 边界命令均在相应逐点回执的 command 字段。输出位于 [Cus500 道路测量目录](../../outputs/campaign-v1/cus500/road/)。[逐档汇总](../../outputs/campaign-v1/cus500/road/points.csv) 包括各档峰值 allocated/reserved、原始实例/秒、平均完整更新秒数、候选和回放情况。输入读取、CPU 环境、CUDA 同步、完整反向和 Adam，以及训练后的回放均计入端到端短测吞吐。

## 正式微调中的数值恢复

RRNCO–VRPTW 在全局更新 8 出现非有限梯度。实际重试在相同的 64 例、100 个起点及可验证相同的随机状态和采样动作上比较损失缩放与作者公式的 logaddexp 实现。后者完成更新。各次训练精度、额外采样和动作散列保存在每批日志中，验证始终调用作者解码器。

RRNCO–CVRP 的前 896 个有效批次有 316 批在 FP16 溢出后采用 FP32 完成。该任务从零基全局更新 896 起固定训练为 FP32，以免反复采集同一批。作者检查点、Adam、学习率、目标、每例 101 起点、16×4 累积和作者验证解码保持原设置。每个批次的全模型参数最大实际位移必须为有限正数。若梯度范数在 float32 为零，另以 float64 核对。对于确为零的策略梯度，回执记录 Adam 计数、真实移动的张量数及同例候选道路里程范围。相关统计另列于逐遍记录，不作为早停判据。
