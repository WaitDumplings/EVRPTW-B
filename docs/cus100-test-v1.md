# Cus100 正式测试

每台服务器领取一个角色，使用三个独立的单卡进程。四台机器合计评估 11 个方法/视图组合，每个组合各跑 500 个 Test1 和 500 个 Test2 实例。NPG6 负责 Chen 与 TERRAN，共 2,000 条逐例记录、4 行汇总。使用训练完成时已经选定的 best 权重。[运行配置](../releases/cus100-test-v1/config.json) · [11 份 best 文件名、字节数和 SHA-256](../releases/cus100-test-v1/weights.json)

## 检出与数据

使用完整 Git 历史，启动器需要提取各方法的历史版本。以下命令在准备放置干净副本的父目录执行。核对打印的 40 位 SHA 与负责人公布的值一致。

```bash
git clone --branch cus100-test-v1 git@github.com:WaitDumplings/EVRPTW-B.git EVRPTW-B-test-run
cd EVRPTW-B-test-run
git rev-parse HEAD
git ls-remote origin refs/tags/cus100-test-v1
```

数据根目录应包含原版 `index.parquet` 和清单中各文件的相对路径。索引 SHA-256 为 `ed068dc130dd3cee92215e621c4c137c307ce66dda204b0d4cc248b8dcea9c37`。两份清单均以 `(city, instance_id)` 升序排列。Test1 在 Chicago、Dallas、Fort Worth、Houston、Los Angeles、New York、Philadelphia、Phoenix、San Antonio、San Diego 各取全部 50 例。Test2 使用 Jacksonville 全部 500 例。文件索引、逐例 Parquet 与原始节点 ID 均在发布时核对。[Test1](../releases/cus100-test-v1/instances-test1.json) · [Test2](../releases/cus100-test-v1/instances-test2.json)

其他机器可从现有数据交付渠道取得相同版本。以下示例在具有 `huggingface_hub` 的 Python 环境中获取本次所需的 1,000 份 Parquet 和发布索引。

```bash
export DATA_ROOT="${DATA_ROOT:-$PWD/../EVRPTW-D-Cus100-test-data}"
python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="MJayTang/EVRPTW-D", repo_type="dataset",
    revision="4f76cb71fc8f922ee60809424663e0a9ffe0b664",
    allow_patterns=["index.parquet", "instances/*/test1/Cus100/*.parquet",
                    "instances/jacksonville/test2/Cus100/*.parquet"],
    local_dir=os.environ["DATA_ROOT"],
)
PY
```

## 环境、源码与权重交付

NPG6 已安装的 EV / POMO 解释器为 `/home/npg/miniconda3/envs/maojie/bin/python`，Python 3.11.13、Torch 2.5.1+cu121。RF 与道路模型使用 `/data/Maojie/EVRPTW_DB/cus100-resource-env/native-gpu27/bin/python`，Python 3.11.11、Torch 2.7.0+cu126。RF 使用 `native-gpu27-deps` 中的 RL4CO 0.7.0。道路方法优先使用 `road-packages` 中的 RL4CO 0.6.0。新主机可在相同架构和 ABI 下复用对应 Conda 环境及依赖层，或按构建清单重建。重建时将 `learning/resources/resource_env.md` 示例中的 `locks` 指向当前检出的 `releases/cus100-test-v1/environment`。启动器参数 `--env-root` 指向包含上述三个子目录的根目录。[环境清单及原生提交](../releases/cus100-test-v1/environment/) · [安装顺序](../learning/resources/resource_env.md)

NPG6 的数据目录是 `/data/Maojie/EVRPTW_DB/EVRPTW-D-HF-public-release-v2`，best 根目录是 `/data/Maojie/EVRPTW_DB/EVRPTW-B-cus100-2080ti/outputs/campaign-v1/jobs`。本机 `/data` 是本地 ext4。下表中的包均已在 NPG6 建好，供负责人通过已有交付渠道分发；其他三台机器使用各自收到文件的本地路径。每份下游包均包括 11 份同一版本的 best，负责人可将角色分配给任意一台合适的机器。包内路径为 `JOB/best.pt`。[主机包、完整 SHA-256 和字节数](../releases/cus100-test-v1/delivery.json)

| 角色 | NPG6 上可领取的权重包 | 卡位 1 / 2 / 3 |
|---|---|---|
| NPG6 | `/data/Maojie/EVRPTW_DB/delivery/cus100-test-v1/NPG6-best.tar` | Chen Test1 / Chen Test2 / TERRAN 两个 split |
| downstream-1 | `/data/Maojie/EVRPTW_DB/delivery/cus100-test-v1/downstream-1-best.tar` | POMO–CVRP / RF-TE–CVRP / RRNCO–CVRP |
| downstream-2 | `/data/Maojie/EVRPTW_DB/delivery/cus100-test-v1/downstream-2-best.tar` | RRNCO+RADAR–CVRP / MatNet+RADAR–CVRP / Lin–EVRPTW |
| downstream-3 | `/data/Maojie/EVRPTW_DB/delivery/cus100-test-v1/downstream-3-best.tar` | RF-TE–VRPTW / RRNCO–VRPTW / RRNCO+RADAR–VRPTW |

每个下游卡位均依次执行 Test1、Test2。除了本机角色包，下游负责人还需领取同一交付目录内的 `external-weights.tar`（原训练适配器构建模型需要的 4 份作者权重）与 `SHA256SUMS`。同目录的 `ev-sparse-tracked-files.tar.gz` 提供 EV 共有评价代码的离线补充。七个原生仓库的来源与提交由 `learning/fetch_sources.py` 固定；其中 EV 使用团队仓库 `EVRPTW_DB_ICLR@09ffe9d`。以下是新主机首次准备的命令。将 `ROLE` 设置为领到的角色，将相应交付包放入 `BUNDLE_DIR`。

```bash
ROLE=downstream-1
BUNDLE_DIR="${BUNDLE_DIR:-$PWD/../cus100-test-v1-packages}"
WEIGHTS_ROOT="${WEIGHTS_ROOT:-$PWD/../cus100-test-v1-weights}"
DEPS="$PWD/.deps"
mkdir -p "$WEIGHTS_ROOT" "$DEPS/learning"
python3 learning/fetch_sources.py --dest "$DEPS/learning"
git -C "$DEPS/learning/EVRPTW_DB_ICLR" sparse-checkout add EVRPTW_Benchmark/Exact/Gurobi_Solver
(
  cd "$BUNDLE_DIR"
  awk -v pack="$ROLE-best.tar" '$2 == pack || $2 == "external-weights.tar"' SHA256SUMS | sha256sum -c -
)
tar -xf "$BUNDLE_DIR/$ROLE-best.tar" -C "$WEIGHTS_ROOT"
tar -xf "$BUNDLE_DIR/external-weights.tar" -C "$PWD"
```

离线部署时可以复制 NPG6 已核验的 `.deps/learning` 到干净检出的 `.deps/learning`。若已有固定提交的 EV sparse checkout 缺少共有评价器，在检出根目录执行 `tar -xzf "$BUNDLE_DIR/ev-sparse-tracked-files.tar.gz"`。原生作者权重供适配器初始化，正式推理随后严格加载相应的 `JOB/best.pt`。

## 模型版本、解码及种子

| 方法 | 视图 | best 遍 | best 评估版本 | 每例解码 |
|---|---|---:|---|---|
| POMO | CVRP | 30 | eaf57ee | 贪心，100 起点 × 8 增广，800 个候选 |
| RF-TE | CVRP / VRPTW | 30 / 30 | 7b2bea4 | 各 100 起点 × 8 增广，800 个候选 |
| RRNCO | CVRP | 0 | eaf57ee | 101 个原生起点槽 × 8 增广，808 个候选 |
| RRNCO | VRPTW | 30 | eaf57ee | 100 个起点槽 × 8 增广，800 个候选 |
| RRNCO+RADAR | CVRP | 2 | 7b2bea4 | 101 个原生起点槽 × 8 增广，808 个候选 |
| RRNCO+RADAR | VRPTW | 30 | 6174d57 | 100 个起点槽 × 8 增广，800 个候选 |
| MatNet+RADAR | CVRP | 30 | 7b2bea4 | 贪心，100 起点 × 1 视图，100 个候选 |
| Lin | EVRPTW | 1 | a6a6a66 | 每例随机采样 100 条，原生上限 444 步 |
| Chen | EVRPTW | 88 | a6a6a66 | 硬约束策略，每例随机采样 1,280 条，原生上限 444 步 |
| TERRAN | EVRPTW | 92 | 6174d57 | 每例随机采样 100 条，max_steps=444 |

RRNCO 与 RRNCO+RADAR 使用贪心推理；CVRP 的 101 是起点槽数，实例仍有 100 个客户。八项微调使用对应原生评估解码器。普通 RRNCO–CVRP 最佳权重来自 `eaf57ee` 的第 0 遍验证，训练最终在 `7b2bea4` 完成。分开记录这两个版本可复原选模时的推理路径。训练期间的非有限梯度整批恢复、logaddexp、AMP/FP32 和完整参数位移检查随对应历史提交保留。[各任务完整训练调度记录](../releases/cus100-test-v1/training/dispatch.json) · [正式训练启动设置](../releases/cus100-test-v1/training/launch.json) · [训练交接](learning-solver-training-handoff.zh-CN.md)

需检查历史训练实现时，用权重索引中的 `completion_code` 或调度记录中该次运行的完整提交提取源树。例如 `git archive 7b2bea47f0c8d4eac4c7ec234d33ba5144cfd802 | tar -x -C "$RESTORED_TREE"`，其中 `RESTORED_TREE` 是预先建好的空目录。正式训练的启动 JSON 及 gzip 压缩的原始清单保存在 `releases/cus100-test-v1/training/`，在历史源树下恢复至其 `outputs/campaign-v1/` 后可逐项复核代码路径、曝光清单及参数。正式测试入口根据所选 best 的评估版本取得适配器，并把外部依赖定位到 `--deps`。需要建立与历史启动器兼容的独立检出时，以下命令只还原文件。以 Chen 的训练版本为例，可替换 `REV` 为对应调度提交。

```bash
FREEZE="$PWD/releases/cus100-test-v1/training"
REV=a6a6a66b1fda2003e2b1b738ad54fb77988aa777
TREE=../EVRPTW-B-restore-chen
git worktree add --detach "$TREE" "$REV"
ln -s "$(realpath "$DEPS")" "$TREE/.deps"
DEST="$TREE/outputs/campaign-v1"
mkdir -p "$DEST/provenance"
cp "$FREEZE/launch.json" "$DEST/"
gzip -dc "$FREEZE/cus100-manifest.json.gz" > "$DEST/cus100-manifest.json"
gzip -dc "$FREEZE/cus500-manifest.json.gz" > "$DEST/cus500-manifest.json"
printf '{"commit":"%s"}\n' "$REV" > "$DEST/provenance/current.json"
```

本轮全部 1,000 例均为 1 个仓库、100 个客户和 10 个充电站，Lin 与 Chen 的原生上限为节点数的 4 倍，即 444 步。

各 split 单独从序号 0 起算，逐例 seed 为 `5678 + ordinal`。EV 按候选序号执行采样；分块时每块使用逐例 seed 加该块首个候选的零基偏移。冻结配置给出各方法的实际候选 batch，所有方法一次处理一个原始实例。每个候选都按源节点编号回放原始有向矩阵，取可行总路程最短者；相同里程保留原生枚举顺序中较早的候选。所有候选均失败的实例保留在 500 的分母中。

普通 RRNCO–CVRP 的发布前复核使用第 0 遍 best、同一原始验证实例和同一 seed。该方法原生混合精度 CUDA 编码在重复调用中出现浮点差异，贪心赢家也可能随之变化。本发布保留实际精度和解码路径。

## 按主机执行

**NPG6** 在上述干净检出内直接执行。物理卡 1、2、3 分别对应上表三个卡位。每个进程只看到自己的单张 GPU。

```bash
BASE=/data/Maojie/EVRPTW_DB
D="$BASE/delivery/cus100-test-v1"
EV_PY=/home/npg/miniconda3/envs/maojie/bin/python
DATA_ROOT="$BASE/EVRPTW-D-HF-public-release-v2"
DEPS="$BASE/EVRPTW-B/.deps"
common=(--host NPG6 --data-root "$DATA_ROOT"
        --weights-root "$BASE/EVRPTW-B-cus100-2080ti/outputs/campaign-v1/jobs"
        --deps "$DEPS" --env-root "$BASE/cus100-resource-env"
        --ev-python "$EV_PY" --out "$D/results/NPG6")
python3 scripts/cus100_test.py verify "${common[@]}"
python3 scripts/cus100_test.py run "${common[@]}" --gpus 1 2 3
"$EV_PY" scripts/merge_cus100_test.py --scope NPG6 --inputs "$D/results/NPG6" \
    --data-root "$DATA_ROOT" --deps "$DEPS" --out "$D/summary/NPG6"
```

**其余三台服务器** 分别设 `ROLE=downstream-1`、`ROLE=downstream-2`、`ROLE=downstream-3`。以下命令沿用本机解包的 `WEIGHTS_ROOT`、数据根目录 `DATA_ROOT` 和原生代码根目录 `DEPS`。按本机安装位置设置 `EV_PY`、`ENV_ROOT`，并将 `GPU_IDS` 设为本次分配的三张空闲物理卡。

```bash
EV_PY="${EV_PY:-/home/npg/miniconda3/envs/maojie/bin/python}"
ENV_ROOT="${ENV_ROOT:-$PWD/../cus100-resource-env}"
RESULTS="${RESULTS:-$PWD/../cus100-test-v1-results}"
GPU_IDS=(0 1 2)
common=(--host "$ROLE" --data-root "$DATA_ROOT" --weights-root "$WEIGHTS_ROOT"
        --deps "$DEPS" --env-root "$ENV_ROOT" --ev-python "$EV_PY"
        --out "$RESULTS/results/$ROLE")
python3 scripts/cus100_test.py verify "${common[@]}"
python3 scripts/cus100_test.py run "${common[@]}" --gpus "${GPU_IDS[@]}"
"$EV_PY" scripts/merge_cus100_test.py --scope "$ROLE" --inputs "$RESULTS/results/$ROLE" \
    --data-root "$DATA_ROOT" --deps "$DEPS" --out "$RESULTS/summary/$ROLE"
```

每次续跑使用同一输出根目录。已完成记录以当前发布 SHA、配置、权重及索引、清单、实例、seed 和搜索设置核验；中断的实例重新执行。推理墙钟在公共读取器提供实例后开始，包括输入变换、策略前向、原生环境交互和动作回传，CUDA 计时边界同步。模型加载和独立 CPU 回放在推理计时之外；`replay_s` 单列。原始记录保存赢家源节点路线、道路米数、车辆数、EV 充电次数、可行候选数、实际尝试数、GPU 与 batch。[仓库计时和回放约定](../README.md#计时和回放)

## 跨机合并

每台机交付 `records.jsonl`、`summary.csv` 和 `audit.json`。负责人将四份主机目录置于 `$D/summary/<角色>`，然后在同一发布检出中运行：

```bash
"$EV_PY" scripts/merge_cus100_test.py --scope all \
    --inputs "$D/summary/NPG6/records.jsonl" \
             "$D/summary/downstream-1/records.jsonl" \
             "$D/summary/downstream-2/records.jsonl" \
             "$D/summary/downstream-3/records.jsonl" \
    --data-root "$DATA_ROOT" --deps "$DEPS" --out "$D/summary/all"
```

合并器核对代码、配置、权重与实例哈希，按 `(method, view, split, instance_id)` 去重校验，逐例重新回放全部已报告赢家。每个方法/视图/split 必须正好有 500 个不同实例。汇总中的可行数及每例推理秒数以全部 500 例计算，平均道路里程（km）与车辆数仅以可行实例计算。NPG6 的验收数量为 2,000 条、4 行，四台合并后的验收数量为 11,000 条、22 行。
