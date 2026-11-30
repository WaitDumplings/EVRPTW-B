# POMO 和 RouteFinder RF-TE 的 Cus100 资源短测

在本仓库根目录执行。共用的 `manifest.json` 先由 `learning/resources/manifest.py` 冻结。扩展训练清单保持相同排序、相同十城验证 ID，附带原文件路径和发布方 SHA-256。每档单独从作者发布权重创建模型、全新的 Adam 和梯度状态。默认 seed 为 42，每档预热一次，随后连续计时两次完整更新。每次更新使用不同原始实例。作者 batch 较大的补充测量也仅有三个优化步。

```bash
python learning/resources/manifest.py
mkdir -p outputs/cus100-2080ti/pr
python learning/resources/pomo_rf_manifest.py
bash learning/resources/pomo_rf.sh pomo cvrp standard
bash learning/resources/pomo_rf.sh rf cvrp standard
bash learning/resources/pomo_rf.sh rf vrptw standard
bash learning/resources/pomo_rf.sh pomo cvrp large
bash learning/resources/pomo_rf.sh rf cvrp large
bash learning/resources/pomo_rf.sh rf vrptw large
```

`pomo_rf.sh` 提供本机运行的解释器和 RF 依赖路径，两个模型的环境可分别通过 `POMO_PYTHON`、`RF_PYTHON`、`RF_DEPENDENCIES` 指向已安装环境。`gpu.sh` 使用同一 GPU 的 UUID、排他锁、EVRPTW-D 读取器和单线程 BLAS/OMP。每个 JSON 的 `packages` 有实测依赖版本。POMO 使用 Torch 2.5.1+cu121；RF 使用 Torch 2.7.0+cu126、RL4CO 0.7.0、TorchRL 0.8.1、TensorDict 0.8.3、Lightning 2.6.6。两个环境均使用 FP32 权重推理。

| 模型 | 来源、参数和阶段 |
|---|---|
| POMO | `yd-kwon/POMO@d7c3d6ea580499a53e874fe9e065f69e799a8551`。`NEW_py_ver/CVRP/POMO/train_n100.py` 指定 100 起点、batch 64、Adam lr 0.0001、weight decay 0.000001、6 层编码器和 8 个注意力头。`CVRPTrainer._train_one_batch` 完整执行策略采样、组内均值 baseline、反向和 Adam 步骤。`test_n100.py` 的 argmax 和 8 个对称增广产生 800 个候选。权重 `checkpoint-30500.pt` SHA-256 `d7a08f6115623eba15cf789db85c0356107178927724815f456188aa075d5ce8`。 |
| RF-TE | `ai4co/routefinder@cc3ab078650e8db62c0562a60f421defe38d5ae3`。`configs/experiment/main/rf/rf-transformer-100.yaml` 继承 `configs/experiment/rfbase-100.yaml` (batch 256、Adam lr 0.0003、weight decay 0.000001、按问题指数奖励归一化 α=0.25、除法)，`configs/trainer/default.yaml` 设 16-mixed 和梯度裁剪 1。实例分别使用单一视图微调。`RouteFinderBase.shared_step` 调用原生 100 起点策略采样、baseline、归一化和 loss，包装器执行 AMP backward、unscale、裁剪及 Adam 更新。为这组已发布权重短测将初始 loss scale 固定为 128；逐更新核实非零有限梯度和参数变化。`routefinder.utils.evaluate` 使用原生多起点贪心和 8 个增广。权重 `100/rf-transformer.ckpt` SHA-256 `eb09cee46108bac04012c2702f7cd4aac64341064167363255f02f2e63167f90`。 |

短测从权重微调起点开始，未恢复作者旧 optimizer、scheduler 及历史 epoch；POMO 的作者 MultiStepLR 里程碑 8001 和 8051、RF 的 270 和 295 均超出本轮范围。本轮验证了参数更新及路线，不覆盖长训的多 epoch 调度、断点恢复或收敛。

坐标沿用 `scaled_coordinates` 的局部等距圆柱投影和单一尺度，需求除以实际车容。POMO 的模型奖励除以该投影的米尺度，RF 的奖励除以当前实例最大道路距离，RF 时间字段映射到 4.6。掩码用本实例容量和 FP64 原始载重，RF 时间窗和返回车场条件用原始道路行驶秒与服务时间。道路矩阵在增广与起点维度复用，显式保留原实例索引。模型网络参数严格加载。回放器统一用物理单位复核路线。

`load_s` 单列首次模型构造、模块导入、加载权重及 CUDA 同步。每个 `e2e_s` 从校验发布的 Parquet SHA 和读取开始，到 CUDA 同步、所有候选逐条核对原始道路里程和可行性、最佳候选通过共享回放器后结束。`model_sync_s` 包括特征拼装、拷贝、原生解码以及训练时的反传、更新和参数变化核验。训练和验证均有缓存预热，OS 文件缓存未清空。`peak_allocated_mib`、`peak_reserved_mib` 分别为该进程 PyTorch CUDA 分配及保留峰值，不包括 CUDA 上下文。每例回执记录矩阵摘要、ID、客户数、全部候选的最大反归一化奖励偏差、可行候选数和优胜路线。`train[].updates` 内为计时更新，`warm` 单列，计数单位为原始训练实例。

RF 的补测在每个 microbatch 内运行相同的 `RouteFinderBase.shared_step`，随后将 loss 除以 2 再 backward。每两个 microbatch 共裁剪一次梯度并更新一次 Adam，测量包括整个有效批次的 256 个原始实例。作者的指数奖励归一化每个 microbatch 刷新一次，故 `128×2` 和单次 `256×1` 有相同的实例数，两个方式的归一化轨迹有差异。每个 `microbatch_updates` 记录单独的 loss 和是否执行了 optimizer step。原生 B256 的失败或完成情况保留在 `*-large.json`。

```bash
bash learning/resources/pomo_rf.sh rf cvrp accum
bash learning/resources/pomo_rf.sh rf vrptw accum
python learning/resources/pomo_rf_summary.py
```

`pr/sweep.csv` 汇总每一档的均值、最短/最长实测更新秒数和内存，`pr/summary.csv` 汇总推荐设置及十城验证。300 例外推使用顺序 B1 的计时乘 30。10,000 例每遍卡时按原始实例端到端吞吐计算，排除了模型加载、保存及额外验证。

`pr/author-sources.json` 记录作者提交、两份权重以及实际调用的 13 个源代码和配置文件的 SHA-256。`pr/environment-pomo.json`、`pr/environment-rf.json` 记录 Python、平台、Torch CUDA 构建和一次相同 CPU 完整训练步实际载入的软件包版本；GPU 测量中的包版本还独立写入各回执。原版 RF 配置设 seed 69420，本轮各档统一采用资源协议的 42。

本机持久环境、跨机器复建及复验记录见 `learning/resources/resource_env.md`。
