# EVRPTW-B Cus100 单卡资源测量协议

本轮固定 EVRPTW-B 提交 `ba8c62a51e1d772133a9c9f4fcebc9a415c78594` 和已发布的 EVRPTW-D v2。使用单台服务器上的一张 RTX 2080 Ti，测量推理与训练开销。所有参数更新均为短测，训练状态在每档开始时重置。正式训练和 Test1/Test2 待协议冻结后运行。

## 输入与设备

- 本地数据根目录为 `/data/Maojie/EVRPTW_DB/EVRPTW-D-HF-public-release-v2`。十个开发城市各有 1,000 个 Cus100 train 和 30 个 val。每城按预先固定的实例 ID 哈希排序取 1 个 val，共 10 个。基础训练清单每城 10 个，大批量探针按同一顺序扩展到每城 80 个。路径、发布文件 SHA-256、solver-input SHA-256 和城市均在清单内。选择和扩展只使用 train/val。[基础清单](../../outputs/cus100-2080ti/manifest.json) · [大批量清单](../../outputs/cus100-2080ti/pr/manifest-large.json)
- 依据用户确认，19 份历史路线统一用发布的 Chicago 首槽 `626c1a86d16d7c06ab213f62` 复核，SHA-256 为 `46f47d619b0b528c0e48a0b1357d8ac4446750838cf3aef46a44ee78d1b28073`。19/19 通过对应视图的公共回放，每份均服务 100 个客户，各份里程差最大 0 米。原回执引用的文件 ID 是 `7e21cd8cd93f6dfcd657ca02`，本次复核证实发布实例上的数值一致性。[逐份结果](../../outputs/cus100-2080ti/historical-public.json)
- 服务器 `npg-To-Be-Filled-By-O-E-M`，AMD Threadripper 3970X，32 核 64 线程。物理 GPU 1、PCI 21:00.0、UUID `GPU-2b152219-8d5f-2a1c-c230-df45655d433a`，显存 11,264 MiB，PyTorch 可见容量约 11,011 MiB，计算能力 7.5。驱动 535.183.01，nvidia-smi 报告兼容 CUDA 12.2。所有进程按 UUID 仅见逻辑 cuda:0，使用同一把 flock 串行，预留的空闲 CUDA 上下文占约 180 MiB。各模型峰值列为进程的 PyTorch allocated/reserved，单位 MiB。系统上下文、库工作区和显示进程可另占显存。[系统环境](../../outputs/cus100-2080ti/environment.json) · [预留回执](../../outputs/cus100-2080ti/reservation-pids.csv)
- POMO 与三种电动车策略使用 Torch 2.5.1+cu121、CUDA 12.1；RF-TE 与 RRNCO/RADAR/MatNet 使用 Torch 2.7.0+cu126、CUDA 12.6。RF-TE 依赖 RL4CO 0.7.0，RRNCO/RADAR 依赖 0.6.0，后两环境均用 TorchRL 0.8.1、TensorDict 0.8.3。底层依赖可以不同，所有视图均从同一提交的 Parquet 读取器读取。正式检查用源节点下标、有向 float64 道路矩阵与公共回放器。OMP、MKL、OpenBLAS 各限制为一线程。[实际包版本](../../outputs/cus100-2080ti/environment) · [作者源码提交](../../outputs/cus100-2080ti/environment/sources.json)
- CVRP 删除充电站并忽略时间窗；VRPTW 按实际道路行驶秒、服务时间、班次及时间窗复核；EVRPTW 包含充电站、能量和 SOC 约束。共同计量是该视图下导出路线的道路米数。论文可能另有组内 baseline、奖励缩放或软约束罚分，各自保留。里程比较应在相同视图和同一实例上进行。

## 配置与训练路径

| 模型及视图 | 初始化、配置来源 | 优化器、作者或团队 batch、训练候选 | 实测训练路径与适配 |
|---|---|---|---|
| POMO · C | 作者 CVRP100 epoch 30500，POMO `train_n100.py` | Adam 1e-4，wd 1e-6，B64，100 起点 | 作者 `CVRPTrainer._train_one_batch`，训练采样、组内均值 baseline、反向、更新。局部投影单尺度坐标和真实车容归一化，道路米数按实例投影尺度缩放，原始载重控制掩码。 |
| RF-TE · C/TW | 作者单一 RF-TE 检查点，`rf-transformer-100.yaml` 及继承配置 | Adam 3e-4，wd 1e-6，B256，100 起点 | 原生 `shared_step`，16 位混合精度，GradScaler 初值 128，裁剪 1。每例最大弧长缩放奖励，TW 与服务时间共用 4.6 标度，物理秒进入道路时间掩码。累积两批期间，原生指数奖励归一化每微批更新一次。 |
| RRNCO · C/TW | 作者各视图 epoch 199，`experiment/rrnet.yaml` | Adam 4e-4，wd 1e-6，B64，C 为 101 条起点轨迹、TW 为 100 | 原生策略、环境、真实道路 reward、POMO 损失和作者配置优化器。按样本逐轴缩放纬经度、归一化需求与矩阵，TW 以班次起点和全班次长度共同映射到 4.6。微调从作者策略权重及新优化器开始。 |
| RRNCO+RADAR · C/TW | RADAR 作者各视图 epoch 199，`experiment/rradar_coords_mm.yaml` | Adam 4e-4，wd 1e-6，B64，C 为 101 条起点轨迹、TW 为 100 | 使用作者 RADAR 编码器及解码器。原始解码表达在部分样本造成 `ExpBackward0` 非有限梯度；失败档和数学等价的稳定计算单独留档。十城推理使用发布策略的原始解码。 |
| MatNet+RADAR · C | RADAR 作者 ACVRP epoch 2100，`Matnet_radar/acvrp/train.py` | Adam 4e-4，wd 1e-6，B64，100 起点 | 最大道路弧归一化、真实车容、矩阵 SVD、原生策略和环境。训练采样，以同例起点均值作 baseline；验证 argmax，100 候选。 |
| Lin · EV | 随机初始化，团队 `EVRPTW_RL/train.py`，sum Structure2Vec | 论文 Adam 1e-3、B128；团队 AdamW 1e-3，wd .01，梯度裁剪 2，单采样 | 分别测前 1,000 次更新的 EMA 基线，以及之后每实例 1 个采样 rollout + 1 个冻结策略贪心基线。训练成本还含站点访问和未完成罚项。周期性替换基线、早停和写盘开销另计。 |
| Chen · EV 软/硬 | 一个随机策略先软后硬，团队 `DRL_TS/train.py` | 论文 Adam 1e-4、Cus100 B64、两阶段各 100 轮 × 250 批；团队默认 B128，AdamW 1e-4，wd .01，裁剪 1 | 每实例一个采样和 greedy baseline，连续经过真实阶段切换。软阶段保留容量、时间、能量罚项，允许完成服务但硬回放不通过；硬阶段启用硬掩码。两阶段共用同一个硬验证口径。 |
| TERRAN · EV | 随机初始化，团队 `TERRAN/trainer.py` 及 `configs/cus100_terran.yaml` | AdamW 1e-4，wd 0，默认 256 实例环境 ×100 轨迹，3 遍 PPO，梯度裁剪 1 | 一个计时周期包括一次完整采样、价值与策略损失、三遍 PPO 的全部反向和优化器步骤。每例仍为 100 轨迹；适配公开站点功率和道路距离，关闭异步读取以显式计入 I/O，本轮将训练步长上限从 150 提至 444，让较长轨迹自然终止。正式预算优先使用原配置的 PPO 时间切片 64、minibatch 4；另测时间切片 4 作为低显存对照。每采集周期执行 3 × min(B,4) 次优化器更新，每步使用 B/min(B,4) 个原始实例的轨迹。额外保留 minibatch 1 对照。训练期验证沿用 100 轨并行采样、180 步上限。 |

C 表示 CVRP，TW 表示 VRPTW，EV 表示 EVRPTW。RRNCO 及其 RADAR 版的 CVRP 原生 101 条起点轨迹覆盖 100 个不同首客户，首客户 1 重复一次，8 次增强共 808 候选。Lin 和 Chen 使用验收提交锁定的团队训练器，无已核实的作者公开训练权重或可直接运行的作者训练仓库。TERRAN 本轮使用该提交锁定的团队版本。三者随机权重的验证仅用于测路径与时间。八个已有权重的模型/视图均严格装载已核实的作者策略权重。配置与文件指纹可在以下清单核对。[权重与推理回执](../../outputs/cus100-2080ti/inference.csv) · [POMO/RF 原生训练配置](pomo_rf.md) · [论文和代码存档](../../../paper_code/README.md)

## 时间口径与外推

训练先预热，再用不同的真实 train 实例执行连续完整更新。计数单位是原始实例，100 起点、数据增强、冻结基线和多遍 PPO 都不会增加分母。CUDA 计时两端同步。训练吞吐包含实际文件读取、转换与设备传输、策略采样、CPU 或 GPU 环境交互、反传及优化器更新。系统文件缓存自然预热。POMO/RF 计入全部候选 CPU 向量核对与赢家回放；道路模型汇总把原生更新时长与额外审计时间相加；电动车训练使用从读入、rollout 到最后 optimizer step 的时长，事后独立回放单列在原始回执。加载时间单列。

推理统一对固定十城逐实例运行，原生解码设置分列。同步模型时长包含把实例转换成推理张量和原生解码；端到端再含读取和 CPU 路线核对。每项的 300 例验证价格以十城完整端到端时间乘 30 估算。电动车训练期验证使用随机权重每城一例；独立 sample100 逐候选评估另列，和训练期验证开销分开。原始十城路线、候选数与损失均在 JSON。

一遍训练用 `10000 / 实测实例每秒 / 3600` 估算卡时，末批按比例计。多卡假设各卡执行不同完整任务，并且每卡能维持本次吞吐。示例预算取八个微调各 10 遍、Lin 和 TERRAN 各 10 遍、Chen 软硬各 5 遍，共 11 个任务、110 遍。每遍做一次 300 例验证，每任务只加载一次。Lin 的前 1,000 次 EMA 更新通过实测有效批换算为实例，剩余实例按冻结基线吞吐计；Chen 的两个阶段串行放在同一卡。排期另计实测的 64 例配对基线：Lin 冻结阶段每 100 次更新一次，Chen 每 250 次更新一次并计入每阶段的末轮。排期按完整任务做负载分配。其误差来自只取每城一例估算验证、短测轨迹长度、物理内存/存储共享、基线探针随轨迹而变化的成本、保存和任务启动开销。排期采用实测的原生 iteration/epoch 训练器，并在每万例后计一次公开 val。如果正式作业切换到团队另一个 `--data-passes` 入口，其每遍末尾另有逐例基线比较，需要重新计费。此处的训练遍数是预算情景。
