# MatNet+RADAR–CVRP：NPG1 完成记录与 Cus500/Cus1000 交接

本分支从 NPG1 实际完成 Cus100 的提交 `209da9b29b043a60148549aa4810c13c283a71e0`（`cus100-scratch-1k-v2`）建立。它保留该实验的模型、原生训练器和已有集成，另加 `learning.matnet_scale`，供其他 GPU 服务器独立运行较大规模的从零训练。训练数据、原生依赖、环境、权重和输出均放在检出之外。

## 已完成的 Cus100

NPG1 的 `matnet-radar-cvrp-0fc26429ec2f48e89449ffa6c9af5ca5` 已完整完成随机初始化的 1,000 epoch：每轮遍历 10,000 个实例，累计 10,000,000 次曝光、157,000 次 Adam 更新，记录 GPU 时间 67.6713 小时。20 次预定验证均为 300/300 回放可行。best 为第 900 轮，平均总道路距离 **85.00122183909401 km**；第 1,000 轮为 85.23663310862455 km。

核对了 1,000 轮记录、累计计数、20 份验证及其 checkpoint 哈希、best/last、最终交付与运行目录的一致性。精简来源及原始文件 SHA-256 见 [NPG1 来源索引](../releases/matnet-radar-handoff/npg1-cus100-provenance.json)。权重仍保留在 NPG1，未随代码提交。

未发现 MatNet 专属的数值修补或故障续跑。实际使用的 RADAR 提交是 `a259579cd1cb34c786942defd24a36004aa301a6`，`Matnet_radar/` 的 12 个源文件均与 [冻结依赖索引](../releases/cus100-scratch-1k-v2/native-source-index.json) 相符。NPG1 上 RRNCO 的 FP16、梯度或 DDP 修订不属于这个 MatNet 实验。

## 代码关系

已经随基线发布、此次保持不变的接入包括：

- `learning/campaign/road.py`：MatNet 的尺寸和起点参数、scratch 初始化、Adam/调度器状态、验证与回放接口。
- `learning/resources/road_matnet.py`：调用作者 `ACVRPTrainer._train_one_batch`，在原训练器外实现微批梯度累积及有向道路回放。
- `adapters/` 与 `learning/scratch/`：输入视图、冻结 Cus100 协议、曲线和来源记录。

新增 `learning/matnet_scale/` 提供独立的 `prepare`、`probe`、`train` 命令及 CPU 测试。原 Cus100 入口仍按其冻结协议使用；新入口不调用 RRNCO 的 DDP 损失实现，也不改变作者模型源码。

## 大规模训练协议

| 项目 | Cus500 | Cus1000 |
|---|---:|---:|
| 每轮 train（十城全部） | 2,000 | 1,000 |
| val（每城 30） | 300 | 300 |
| 默认原生训练起点数 | 500 | 1,000 |
| 默认 greedy 验证起点数 | 500 | 1,000 |
| 训练／验证坐标视图数 | 1 / 1 | 1 / 1 |
| 1,000 轮累计曝光 | 2,000,000 | 1,000,000 |

使用发布数据集 `MJayTang/EVRPTW-D` 修订 `4f76cb71fc8f922ee60809424663e0a9ffe0b664`。`index.parquet` 的 SHA-256 必须为 `ed068dc130dd3cee92215e621c4c137c307ce66dda204b0d4cc248b8dcea9c37`。只使用十个开发城市的 train/val，不读取 Test1/Test2 来选模。准备阶段验证所选实例的完整文件哈希、v2 schema 和索引身份；清单使用相对路径，可在不同主机定位同一输入。

训练 seed 默认 1234。城市内按 `sha256('evb-campaign-v1/' + instance_id)` 排序、逐序号交错十城；每个绝对 epoch 使用独立的 `random.Random(f'evb-v1/{seed}/{epoch}')` 无放回洗牌。验证按清单固定顺序和 `5678+i`，并保存、恢复训练 RNG。

新入口明确设置 `float32_matmul_precision="highest"` 并记录数值执行设置；旧 Cus100 启动器设为 `"medium"`。因此这不是在不同硬件上逐位复现 Cus100 的入口，须按新配置单独标识运行。模型与作者训练损失保持不变。

保持 MatNet 原生 FP32、Adam 初始 LR `4e-4`、weight decay `1e-6`、原生绝对 epoch 里程碑 `[2001, 2101]`，因此 1,000 轮内不触发这两个衰减点。有效 batch 默认 64，通过微批累积；最后不足 64 的 batch 只按实际实例数计算。reward 是负的原生归一化道路距离，无量纲；验证距离来自原始有向道路矩阵的独立回放，单位为米／公里，不能把训练 reward 当作道路距离。

每 50 轮完整验证 300 例，greedy、一个坐标视图。best 首先比回放可行数，再比共同可行实例的平均距离，平局或共同集合为空时保留较早轮。保存逐例路线和回放、每轮训练曲线、验证曲线、best、完整可续训 last 及 SHA-256。

新入口为**单 GPU、单进程**。可在不同服务器或不同 GPU 上分别启动 Cus500 和 Cus1000。默认所有客户起点会显著增加显存；先在目标 GPU 短测微批。若明确调整 `--starts` 或 `--val-starts`，运行配置会记录这一协议差异，不能与全起点结果混称。使用较小 micro 不会减少每轮训练实例数。

## 目标服务器准备

检出本分支并记录 `git rev-parse HEAD`。准备冻结的原生依赖目录（包含 `learning/RADAR/Matnet_radar/` 和读取器），参见 [原发布文档](cus100-scratch-1k-v2.md) 的依赖包及校验和、[冻结环境清单](../releases/cus100-test-v1/environment/) 和 [环境安装顺序](../learning/resources/resource_env.md)。本交接沿用 Cus100 冻结读取器 `f8fffc4e5d202c15a4e705656174e821eb4dfe74`；它与早期 Gurobi 评测的读取器版本无关。入口核对冻结索引中的 MatNet 与读取器文件。MatNet scratch 不需要作者权重。

以下变量全部替换成目标主机的实际路径。`PYTHONPATH` 的道路依赖层要在共享层之前，以加载 RL4CO 0.6.0。代码不会替目标主机安装或修改环境。

```bash
REPO=/absolute/path/EVRPTW-B
DATA=/absolute/path/EVRPTW-D
DEPS=/absolute/path/native-deps
ENV_ROOT=/absolute/path/cus100-resource-env
PYTHON="$ENV_ROOT/native-gpu27/bin/python"
OUT=/absolute/path/matnet-scale-results
GPU=0
cd "$REPO"
export PYTHONPATH="$ENV_ROOT/road-packages:$ENV_ROOT/native-gpu27-deps:$REPO"
export EVB_DEPS="$DEPS"
export EVRPTWD_READER="$DEPS/learning/EVRPTW-D-HF"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_MODE=disabled
mkdir -p "$OUT"
```

运行命令见下文。准备清单只用 CPU；GPU 短测与正式训练使用不同输出目录。正式训练第一次运行创建新目录，恢复时重复相同命令、配置和输出目录。

```bash
# 先选规模；另一项改为 N=1000，并使用不同 OUT 子目录／GPU。
N=500
MANIFEST="$OUT/cus${N}-manifest.json"
"$PYTHON" -B -m learning.matnet_scale prepare \
  --customers "$N" --data-root "$DATA" --manifest "$MANIFEST" --workers 4

# 先以 micro=1 做一次完整有效 batch（64 实例）的原生优化更新，
# 再做一个实例的全起点 greedy 验证。此目录永久标为 probe，不计正式训练。
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -Bu -m learning.matnet_scale probe \
  --customers "$N" --data-root "$DATA" --manifest "$MANIFEST" --deps "$DEPS" \
  --out "$OUT/probe-cus${N}-micro1" --microbatch 1 --batch-size 64 \
  --epochs 1000 --seed 1234 --starts "$N" --val-starts "$N" --val-every 50 \
  --probe-updates 1 --probe-val-count 1
```

在目标机查看 `probe.json` 的更新时间、吞吐和显存峰值，按可用显存选择 `MICRO`。可把微批按 1、2、4、8… 逐步增加，每次使用新的 probe 目录；保持起点和有效 batch 不变。超出有效 batch 的 micro 不会增加实际批量。以下 `MICRO=1` 是保守起点，不是对目标卡最佳吞吐的承诺。

```bash
MICRO=1
RUN="$OUT/cus${N}-scratch-s1234-1000ep-k${N}"
# 建议在目标服务器的 tmux 或已有作业管理器中运行。
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -Bu -m learning.matnet_scale train \
  --customers "$N" --data-root "$DATA" --manifest "$MANIFEST" --deps "$DEPS" \
  --out "$RUN" --microbatch "$MICRO" --batch-size 64 \
  --epochs 1000 --seed 1234 --starts "$N" --val-starts "$N" --val-every 50

# 中断后，用同样参数、同样 RUN，末尾加 --resume。
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -Bu -m learning.matnet_scale train \
  --customers "$N" --data-root "$DATA" --manifest "$MANIFEST" --deps "$DEPS" \
  --out "$RUN" --microbatch "$MICRO" --batch-size 64 \
  --epochs 1000 --seed 1234 --starts "$N" --val-starts "$N" --val-every 50 --resume
```

每个输出目录只允许一个写进程。默认每 24 次更新保存可续训断点；恢复时核对原配置、源码、manifest、数值环境和 GPU 型号，恢复模型、Adam、调度器及 Python/NumPy/Torch/CUDA RNG，回退并归档断点后的日志尾部。保留同一运行的 `last.pt`、`run.json`、`events.sqlite`、定期验证 checkpoint 和逐例结果；仅复制模型参数不足以准确续训。probe 与 train 的配置身份不同，禁止把 probe 目录直接当正式训练续跑。

## 验收范围

NPG1 上核实了已完成 Cus100 的来源；本次交接的 23 项 CPU 测试通过，包含中断恢复后的模型、Adam、调度器及 RNG 一致性。三个规模的完整 train/val 清单顺序逐项匹配已有冻结清单；MatNet 12 个文件和读取器 28 个文件的冻结哈希全部一致；三个规模各一份真实实例经冻结读取器生成完整、有限值的 FP32 MatNet 输入，全程未初始化 CUDA。**未在 NPG1 对 Cus500/Cus1000 执行 GPU 训练或显存短测**，以免影响正在运行的其他作业。目标机应先成功完成 `probe` 的原生更新、有限梯度和回放，再启动训练；短测吞吐及峰值显存回执用于决定 micro 和估算工期。不能用旧 Cus100 的 67.67 GPU 小时直接推算大规模耗时。
