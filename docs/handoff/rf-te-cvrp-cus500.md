# RF-TE–CVRP 从零训练 Cus500

这份交接面向单机四张 RTX 2080 Ti。`learning.rf_cus500` 只运行 RF-TE 的 CVRP 视图。固定训练 1,000 轮，每轮 2,000 个实例。原运行的代码基线、AMP 修复和依赖核对见[代码与环境来源](rf-te-dependencies.md)。

## 安装

需要 Linux x86_64、Python 3.11（含 venv）、Git、仓库读取权限和能运行 PyTorch CUDA 12.6 构建的 NVIDIA 驱动。以下命令从同一个 Bash 终端执行。安装器会核对 Python 包哈希、实际导入的 RouteFinder 和 RL4CO 源码、PyTorch 的 `sm_75` 支持以及随机初始化的模型。

```bash
git clone --single-branch --branch handoff/rf-te-cvrp-cus500-4x2080ti git@github.com:WaitDumplings/EVRPTW-B.git EVRPTW-B-rf-cus500
cd EVRPTW-B-rf-cus500
git rev-parse HEAD
unset PYTHONPATH PYTHONHOME
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/rf_cus500/install.sh
```

## 下载固定数据

从仓库根目录执行。下载器先从 `MJayTang/EVRPTW-D` 的 revision `4f76cb71fc8f922ee60809424663e0a9ffe0b664` 取得 `index.parquet`，核对 SHA-256 `ed068dc130dd3cee92215e621c4c137c307ce66dda204b0d4cc248b8dcea9c37`。它只取 `n=500` 的 train 和 val，按索引相对路径存放，约 20.7 GiB。重复执行会复用哈希匹配的文件。

```bash
python -m learning.rf_cus500.data --data .deps/EVRPTW-D --workers 4
python -m learning.rf_cus500.data --data .deps/EVRPTW-D --verify-only
```

应得到十城各 200 train、30 val，总数 2,000 和 300。清单 SHA-256 为 `faf900e60deef753037847ab54e30b3951f186a108c638d544b3949ada0677e9`。清单沿用 Cus500 先导试验的城内 ID 哈希排序、城际交错顺序。训练每轮按 `permutation(2000, epoch)` 洗牌，验证始终采用固定清单顺序。

## 四卡短测

指定四张空闲卡，按可见列表顺序分给四个进程。每个进程只看见自己的卡。四卡训练使用 FP16 autocast、FP32 参数和 Adam 状态，GradScaler 初始值 128。安装和短测均可在本机完成，无需复制旧的模型、源码树或外部数据读取器。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONHASHSEED=1234 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=index,name,uuid,memory.free --format=csv
python -m torch.distributed.run --standalone --nproc-per-node=4 -m learning.rf_cus500 fresh --smoke --data .deps/EVRPTW-D --out outputs/rf500-smoke --microbatch 1 --accumulation 13
python -m torch.distributed.run --standalone --nproc-per-node=4 -m learning.rf_cus500 resume --smoke --data .deps/EVRPTW-D --out outputs/rf500-smoke --microbatch 1 --accumulation 13
cat outputs/rf500-smoke/last.json
```

第一条训练命令从 seed 1234 随机初始化，完成 52 例和 1 次 Adam 更新后退出。第二条从同一作业的 `last.pt` 恢复，完成下一批并用首个 val 实例做 4,000 个候选的验证。核对 `run.json` 中四张卡的 UUID、`last.json` 的 `updates=2` 和 `offset=104`、`status.json` 中正的 `parameter_delta`，以及 `smoke-validation.json` 的独立回放。短测和正式训练使用独立目录与配置标记。

## 正式训练

首次启动使用空目录。以下命令可在持久的终端会话内执行。新会话先进入同一仓库并激活虚拟环境。训练入口会创建全新的策略、Adam、MultiStepLR 和奖励归一化状态。

```bash
unset PYTHONPATH PYTHONHOME
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONHASHSEED=1234 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m torch.distributed.run --standalone --nproc-per-node=4 -m learning.rf_cus500 fresh --data .deps/EVRPTW-D --out outputs/rf500 --microbatch 1 --accumulation 13
```

- 每卡 `--microbatch` 个原始实例，累积 `--accumulation` 次前向及反向后同步梯度。默认全局有效 batch 为 4 × 1 × 13 = 52。每轮 38 个完整批次，最后 24 例按每卡 6 例提交一次更新。每轮共 39 次更新，全程共 2,000,000 次实例曝光、39,000 次更新。两项参数可在新作业启动时设置。尾批按实际例数加权，无填充或丢弃。
- 每例保留 500 个原生客户起点，训练采用单视图采样。各进程用相同 seed 构建 RF-TE，随后用 `1234 + rank` 采样。沿用 RMS 归一化、容量掩码和原始有向道路矩阵。每个同步微批在四卡间汇总奖励均值，按原生指数平均（α=0.25）做除法归一化。训练同时核查每条候选的距离、访问和容量，再独立回放优胜路线。
- Adam 初始学习率 `3e-4`，weight decay `1e-6`，梯度范数上限 1。第 270、295 轮结束时学习率各乘 0.1。遇到 AMP 梯度溢出，各卡同步降低缩放系数，恢复随机流、策略缓冲区和归一化状态，重算同一整批，最多重试 8 次。
- 第 250、500、750、1,000 轮由 rank 0 在独立随机流中验证固定 300 例，其他进程等待。第 i 例使用 `5678+i`，i 从 0 开始。greedy 解码 500 起点 × 8 视图，选回放可行且总道路里程最短的路线。best 先比可行数，再比较并列轮次共同可行 ID 的平均距离。交集为空或再并列时取较早轮次。

## 中断恢复

等前一次进程组退出后，在仓库根目录执行。沿用该次 Cus500 正式训练的版本、目录、数据和批量参数。

```bash
unset PYTHONPATH PYTHONHOME
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONHASHSEED=1234 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m torch.distributed.run --standalone --nproc-per-node=4 -m learning.rf_cus500 resume --data .deps/EVRPTW-D --out outputs/rf500 --microbatch 1 --accumulation 13
```

rank 0 在初始化、每 10 次 Adam 更新和每轮结束时原子替换 `last.pt`。它包含策略、Adam、调度器、缩放器、奖励归一化状态、每张卡的随机流、训练曲线及轮内偏移。恢复按断点的下一个实例继续，断点之后的未保存计算会重做。验证中断时可复用与该轮权重哈希一致的完整记录。

## 输出

所有正式记录由 rank 0 写到 `outputs/rf500`。保留整个目录以便续跑。

| 文件 | 内容 |
| --- | --- |
| `run.json`、`status.json`、`last.json` | 版本、设备和配置，最新批次指标，已落盘的下一个 epoch 和轮内偏移、断点哈希 |
| `train_curve.csv` | 每轮原生 loss、原始 reward、实际实例数、更新次数、学习率和溢出重试数。reward 为有向总道路距离取负再除以该例矩阵的最大米数，先对 500 个起点取均值，再按实例平均 |
| `checkpoints/`、`validation/`、`val_curve.csv` | 四个选模轮次的 checkpoint、逐例路线及回放、可行数与可行例平均公里数 |
| `best.pt`、`best.json`、`last.pt`、`complete.json` | 验证选中的模型与选模依据、可续训状态、完成回执 |

## 移交端实测

交付机的两张 RTX 6000 Ada 当时都在执行另一个训练任务。本次使用 CPU FP32 与四进程 Gloo 实测随机初始化、同步更新、保存、恢复和单例验证。另在同一分片逻辑上运行了 52 例完整批及 24 例尾批，检查了全部 1,000 轮的采样计划。四张 RTX 2080 Ti 上的 NCCL、FP16、显存和吞吐以新机短测为准。
