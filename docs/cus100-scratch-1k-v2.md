# Cus100 从零训练主实验

四台机器训练 11 个方法/视图组合，每项从 seed 1234 的原生随机初始化跑满 1,000 个 epoch。负责人下发发布标签 `cus100-scratch-1k-v2` 的完整 40 位 SHA。训练、续跑、验证、选模及测试使用同一个干净检出。NPG3 已占用。本轮的 GPU 作业只在下表的对应主机启动。

| 主机 | 卡位、顺序 | 测试交付 |
|---|---|---:|
| NPG6 | GPU 1 Chen–EVRPTW，GPU 2 POMO–CVRP，GPU 3 RF-TE–VRPTW。最先完成的卡追加 RF-TE–CVRP 一次 | 4,000 条，8 组 |
| NPG5 | 卡位 1 RRNCO–CVRP，卡位 2 RRNCO–VRPTW，卡位 3 Lin–EVRPTW | 3,000 条，6 组 |
| NPG1 | 卡位 1 RRNCO+RADAR–CVRP，卡位 2 RRNCO+RADAR–VRPTW，卡位 3 MatNet+RADAR–CVRP | 3,000 条，6 组 |
| RTX A6000 服务器 | 任选一张空闲 RTX A6000，先比较 TERRAN 的三种 PPO 更新大小，再在同一张卡训练并测试 TERRAN–EVRPTW | 1,000 条，2 组 |

请负责人将此文档与新标签 SHA 分发到 A6000、NPG5 和 NPG1，取代上一版推理任务。旧实验保留于各机的 `campaign-v1` 和 `cus100-test-v1` 目录，八项使用作者权重初始化的历史训练统一记为 `transfer`。

## 准备代码、数据与环境

以下命令使用 Bash。每台机器将 `BASE`、`DATA`、`ENV_ROOT`、`EV_PY` 改为其实际接收或安装路径。示例给出 NPG6 的实际位置。数据、环境和训练产物均放在 Git 检出之外。负责人可从 NPG6 的 `/data/Maojie/EVRPTW_DB/delivery/cus100-scratch-1k-v2` 领取材料，经现有交付渠道传至各机。

```bash
TAG=cus100-scratch-1k-v2
BASE=${CUS100_BASE:-/data/Maojie/EVRPTW_DB}
D="${CUS100_DELIVERY:-$BASE/delivery/$TAG}"
REPO="${CUS100_REPO:-$BASE/EVRPTW-B-scratch-v2-run}"
DATA="${CUS100_DATA:-$BASE/EVRPTW-D-HF-public-release-v2}"
DEPS="${CUS100_DEPS:-$D/native-deps}"
ENV_ROOT="${CUS100_ENV_ROOT:-$BASE/cus100-resource-env}"
EV_PY="${CUS100_EV_PY:-/home/npg/miniconda3/envs/maojie/bin/python}"
mkdir -p "$D"
# 首次安装时在父目录执行。已有该标签检出时从 cd 开始。
git clone --branch "$TAG" git@github.com:WaitDumplings/EVRPTW-B.git "$REPO"
cd "$REPO"
git rev-parse HEAD
git ls-remote origin "refs/tags/$TAG"
```

核对两行提交号及负责人回执。训练代码和数值修订都在此检出中。各拆分的输入 ID、相对文件名、哈希、顺序和预定解码参数由发布文件固定。[实验配置](../releases/cus100-scratch-1k-v2/config.json) · [训练与验证清单](../releases/cus100-test-v1/training/cus100-manifest.json.gz) · [Test1 清单](../releases/cus100-test-v1/instances-test1.json) · [Test2 清单](../releases/cus100-test-v1/instances-test2.json)

- **原生代码。** 各机领取 `$D/native-deps.tar.gz`，包括已固定版本的模型、环境、读取器及适配器所用源码，解包后为 `$D/native-deps/learning/`。包内去除了作者模型权重。全套文件哈希和原始提交随发布保存。[原生依赖索引](../releases/cus100-scratch-1k-v2/native-source-index.json)
- **数据。** 领取 NPG6 的 `/data/Maojie/EVRPTW_DB/EVRPTW-D-HF-public-release-v2`，或使用数据集 `MJayTang/EVRPTW-D` 的发布修订 `4f76cb71fc8f922ee60809424663e0a9ffe0b664`，保留 `index.parquet` 和清单中所有 Cus100 文件的相对路径。训练只读取十城 train，定期验证读取 val，获得全局测试索引后读取两个 test split。
- **Python 和 CUDA。** POMO、Lin、Chen 和 TERRAN 使用 `maojie`（Python 3.11.13，Torch 2.5.1+cu121）。RF-TE 和五项道路模型使用 `$ENV_ROOT/native-gpu27/bin/python`（Python 3.11.11，Torch 2.7.0+cu126），RF 载入 `native-gpu27-deps` 的 RL4CO 0.7.0，道路模型优先载入 `road-packages` 的 RL4CO 0.6.0。相同 ABI 的服务器可从 NPG6 取得 `/home/npg/miniconda3/envs/{maojie,fuN}` 和 `/data/Maojie/EVRPTW_DB/cus100-resource-env`。重建时使用仓库内冻结版本清单及原安装顺序，将安装指引中的 `locks` 指向当前检出的 `releases/cus100-test-v1/environment`。[冻结版本清单](../releases/cus100-test-v1/environment/) · [环境安装顺序](../learning/resources/resource_env.md)

```bash
# 收到依赖包的主机首次执行；NPG6 已备有解包后的目录。
( cd "$D" && echo '2ac45a7a8fc572ac351ebe066af8bab46905808da06f9906b2b03fd2986c52ca  native-deps.tar.gz' | sha256sum -c - && tar -xzf native-deps.tar.gz )
```

**历史 EV 材料。** NPG5 另领取 `$D/NPG5-Lin-campaign-v1.tar`，A6000 另领取 `$D/A6000-TERRAN-campaign-v1.tar`。两个包均含完整 `last.pt`、所有已保存的选模轮断点、逐例验证、各轮训练摘要、逐更新 SQLite、启动配置、代码提交和环境记录。可在独立历史目录解包审阅。审计覆盖 Lin 和 Chen 各 31,300 次历史训练更新、TERRAN 62,500 个采集周期。历史日志有优化 loss，却缺少采集时的原始轨迹 reward，因而三种 EV 方法在新主实验均从第 1 轮重启。两份包的大小、SHA-256、断点位置、状态字段、旧版本提交和归档结论均已入库。[历史 EV 审计及包索引](../releases/cus100-scratch-1k-v2/ev-history.json)

## 每台机器开训与续跑

在上述 Bash 环境和干净检出中定义两个命令。相同任务的续跑再次执行相同的 `run_host` 命令，沿用同一 `D`、run 目录及 TERRAN 选择回执。恢复时保留整个 `$D/runs/$ROLE/jobs/<job>`，其中 `last.pt` 和 `events.sqlite` 必须来自同一作业。每次更新可追溯到 GPU UUID、epoch、实例顺序、随机状态、优化器、调度器、原生基线及精度状态。协调程序与各机训练程序可在各自的作业管理器下长期运行。

```bash
host_args() {
  OUT="$D/runs/$ROLE"
  common=(--host "$ROLE" --gpus "${GPU_IDS[@]}" --out "$OUT" --delivery "$D"
          --data-root "$DATA" --deps "$DEPS" --env-root "$ENV_ROOT" --ev-python "$EV_PY")
}
run_host() {
  host_args
  "$EV_PY" -B -m learning.scratch.launch verify "${common[@]}" &&
  "$EV_PY" -Bu -m learning.scratch.launch campaign "${common[@]}" "$@"
}
```

**NPG6。** 启动三张卡的训练与后续测试。另一个终端启动总协调命令，见下文。

```bash
ROLE=NPG6
GPU_IDS=(1 2 3)
run_host
```

**NPG5。** 首次启动与续跑的卡位依次对应普通 RRNCO 两个视图、Lin。下游三卡命令默认使用 0、1、2，当地负责人可按空闲 GPU 编号替换，保持数组顺序。

```bash
ROLE=NPG5
GPU_IDS=(0 1 2)
run_host
```

**NPG1。** 依次对应 RRNCO+RADAR 两个视图、MatNet+RADAR。

```bash
ROLE=NPG1
GPU_IDS=(0 1 2)
run_host
```

**A6000。** 固定每次采集 16 个不同训练实例、每例 100 条轨迹、上限 444 步，PPO 遍数固定为 3。分别测试每次 AdamW 更新使用 4、8、16 个原始实例，时间分块独立设为 64。每种设置使用新进程、相同 seed 和相同 train ID，做一次预热与三次计时，每次均完整采集并完成三遍更新。回执列出整体实例/秒、采集与 PPO 时间、每候选的真实更新次数、峰值 allocated/reserved、显卡型号和 UUID。在成功完成整周期的设置中选吞吐最高者，同速取峰值显存较低者。`selection.json` 随 A6000 的第一次训练配置一并回传，续跑使用原文件。

```bash
ROLE=A6000
GPU_IDS=(0)
choice="$D/terran-sweep/selection.json"
uuid=$(nvidia-smi -i "${GPU_IDS[0]}" --query-gpu=uuid --format=csv,noheader)
# 首次开训执行。已通过本次标签完成短测并保存回执时，直接复用 choice。
CUDA_VISIBLE_DEVICES="$uuid" "$EV_PY" -Bu -m learning.campaign.ev_terran_sweep \
  --data-root "$DATA" --deps "$DEPS" --out "$choice" --time-chunk 64 --cycles 3
run_host --ppo-choice "$choice"
```

只执行训练并生成本机索引可调用 `learning.scratch.launch train`，参数与 `campaign` 相同。使用 `campaign` 时，训练完成后程序等待本机交付目录的 `test-ready.json`，随后自动执行本机两份 split 并汇总。若需从测试阶段恢复，使用后文单独的测试命令。

## 训练预算、验证与选模

十城各 1,000 例构成每轮 10,000 例的完整训练集。固定清单先按各城市稳定哈希顺序交错排列，每个绝对 epoch 再用独立的 `random.Random(f"evb-v1/1234/{epoch}")` 生成无放回排列。所有方法使用相同次序，每项累计曝光 10,000,000 例。每轮最后的短 batch 按真实实例计入统计。所有多起点方法的训练只输入一个视图。普通 RRNCO 及其 RADAR 变体在 CVRP 的 101 指原生起点槽数。

| 训练任务 | 优化器与初始 LR | 物理 / 有效实例 batch | 每例起点或轨迹 | 定期验证的每例预算 |
|---|---|---:|---:|---|
| POMO–CVRP | Adam 1e-4 | 64 / 64 | 100 | greedy，100 起点 × 8 增广 |
| RF-TE–CVRP / VRPTW | Adam 3e-4 | 128 / 256 | 100 | greedy，100 × 8 |
| RRNCO–CVRP / VRPTW | Adam 4e-4 | 16 / 64 | 101 / 100 | greedy，原生起点 × 8 |
| RRNCO+RADAR–CVRP / VRPTW | Adam 4e-4 | 32 / 64 | 101 / 100 | greedy，原生起点 × 8 |
| MatNet+RADAR–CVRP | Adam 4e-4 | 32 / 64 | 100 | greedy，100 × 1 |
| Lin–EVRPTW | AdamW 1e-3 | 32 / 32 | 1 | greedy 1 轨，666 步 |
| Chen–EVRPTW | AdamW 1e-4 | 32 / 32 | 1 | hard greedy 1 轨，666 步 |
| TERRAN–EVRPTW | AdamW 1e-4 | 采集 16，每次更新 4/8/16 由短测选定 | 100 | sample 100 轨，180 步 |

每次计算的原生 loss 按实际归约权重汇总，分项写入训练曲线。每例先对所有采样起点或轨迹平均 reward，再按真实实例平均。TERRAN 在采集结束时读取有效转移的未折扣回报，同一批轨迹的三次 PPO 使用只计一次 reward。训练配置保存各 job 实际精度、初始 LR、调度器单位及里程碑。Lin 使用前 1,000 次更新的 EMA 和其后的冻结贪心基线，按原步数节奏比较基线。

- POMO、RF-TE 和 MatNet+RADAR 的 reward 为负的原生归一化道路距离。RRNCO 与 RRNCO+RADAR 使用负道路米数。具体方法的单位与约束项随其训练配置记录。
- Lin 的 reward 为负的归一化道路成本，含每次访站 0.3 的罚项及失败时 `100 × (1 + 未服务比例)`。Chen 的软阶段为 epoch 1–50，硬阶段为 51–1,000。两阶段均记录负的归一化道路成本和未完成罚项，软阶段还扣容量、时间和电量三项违规成本。上述 EV reward 使用各实例原生归一化尺度，保留无量纲原始值。
- TERRAN 的距离回报为负归一化道路距离增量，保留原生非法动作或无可行动作罚项，PBRS 关闭。PPO loss 的策略项、价值项和熵按有效转移加权，每个 AdamW 更新形成一个目标。

验证取十城各 30 例，每次完整验证 300 例。第 50、100、…、1,000 轮共 20 次，逐例 seed 为 `5678 + 清单内零基序号`，验证进程与训练 RNG 隔离。保留每例可行性、源节点赢家路线、道路里程、候选预算及回放记录。按可行例数选 best；并列轮次在共同可行实例集合上比较平均道路里程；交集为空或均值相同取较早轮。Chen 的 50 轮验证照常保存，100–1,000 轮每 50 轮的验证参与选模。

## 第 300 轮、11 份索引和集中测试

NPG6 的协调进程使用以下命令，独立于训练卡工作。查看 `$D/global/status.json` 可跟踪各项 run ID、曝光、实际更新、GPU 小时、完整绝对 epoch、收件和测试情况。

```bash
"$EV_PY" -Bu -m learning.scratch.coordinate --out "$D/runs/NPG6" --delivery "$D" \
  --data-root "$DATA" --deps "$DEPS"
```

每个作业在 `$D/runs/$ROLE/jobs/<job>/` 保存 `train_curve.csv`、`train_curves.png`、`val_curve.csv`、`val_curves.png`、`validation/`、`run.json`、`best.pt`、`last.pt` 与哈希。曲线显示逐轮原始 loss/reward、阶段、实例数、更新数、学习率和实际 GPU 小时。每项到 300 轮就生成当次验证与曲线回执，同一训练继续至 1,000 轮。每台机应按以下节点经既有渠道传给 NPG6，保留相对目录与文件名。

1. 第 300 轮回传 `$D/training/<job>/epoch-0300/`，包含当次逐例验证、曲线、run ID 和累计曝光。NPG6 形成 `$D/milestones/<job>/epoch-0300/report.json`。
2. 每项训练完成后回传 `$D/training/<job>/final/` 及 `$D/indices/<job>.json`。best 权重留在相应主机供下一步加载。NPG6 核验全部 11 份索引后生成 `$D/test-ready.json`。负责人将该文件逐字节分发到各机相同的交付相对路径，作为统一开测通知。全局训练曲线按 run ID、方法、绝对 epoch 拼接，并核对重叠数据。
3. 每机两份 split 均完成后回传 `$D/summary/$ROLE/{records.jsonl,summary.csv,audit.json}`。NPG6 按方法、视图、split、instance ID 四字段验证唯一性，逐一核验代码、配置、run ID、best 的选模轮次、权重及回放。结果写入 `$D/summary/all/`，共 11,000 条、22 组，每组 500 个唯一实例。

各机可用以下命令单独执行已获准的正式测试与本机汇总，或恢复中断的测试。使用与本机训练相同的 `ROLE` 和 `GPU_IDS`，保留已产出的记录和权重根目录。

```bash
host_args
"$EV_PY" -Bu -m learning.scratch_eval test --host "$ROLE" --gpus "${GPU_IDS[@]}" \
  --gate "$D/test-ready.json" --jobs-root "$OUT/jobs" --deps "$DEPS" \
  --data-root "$DATA" --env-root "$ENV_ROOT" --ev-python "$EV_PY" --out "$D/test/$ROLE"
"$EV_PY" -Bu -m learning.scratch_eval merge --scope "$ROLE" --gate "$D/test-ready.json" \
  --inputs "$D/test/$ROLE" --data-root "$DATA" --deps "$DEPS" --out "$D/summary/$ROLE"
```

Test1 覆盖十城各 50 例，Test2 使用 Jacksonville 500 例。两个 split 分别按冻结清单从 seed 5678 开始，逐例加一。Chen 用 1,280 条采样，Lin、TERRAN 各用 100 条采样，TERRAN 的正式测试上限为 444 步。多起点方法沿用表中的 greedy 候选预算。每个候选按对应问题视图在原始有向道路矩阵上回放，以最短可行道路里程的路线为赢家。所有尝试失败的实例保留在可行率和平均推理耗时的分母。每条记录附赢家路线、里程、车辆数、EV 充电次数、可行性、尝试数、实测 GPU 与推理 batch。平均里程和平均车辆数以可行实例为分母，汇总表在耗时旁列出设备型号和 batch。训练、调参和选模只使用 train/val。
