# RF-TE–CVRP 四卡训练与评测

本分支从 `e4500a0d0431e5fdd106a0661907a240e84428fd` 的 Cus500 交付代码整理而来。两个规模分别随机初始化，使用 EVRPTW-D 的 CVRP 投影，保留原始有向道路距离、客户需求和载重约束。数据中的时间窗、电量与充电站不进入本任务。

## 正式配置

[四卡启动脚本](../../scripts/rf_cvrp/train.sh) 使用下表中在 4 张 RTX 2080 Ti 上跑完的设置。每个作业训练 1,000 轮，每轮无放回遍历训练集。两者都用 seed 1234、Adam、weight decay `1e-6`、梯度范数上限 1。每 50 轮验证一次，每次完整覆盖 300 例。

| 规模 | 每轮实例 | 每卡微批 | 累积次数 | 全局 batch | 尾批 | 更新/轮 | 初始 LR | 完成哪些轮后 LR 乘 0.1 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Cus500 | 2,000 | 5 + 5 + 3 | 3 | 52 | 24 | 39 | 3e-4 | 270、295 |
| Cus1000 | 1,000 | 6 | 1 | 24 | 16 | 42 | 1e-4 | 900、983 |

Cus500 保留原作业的衰减时点。Cus1000 按 [RouteFinder 论文附录 C.2](https://arxiv.org/pdf/2406.15007#page=27) 中 270/300、295/300 的相对进度设置里程碑，第 901 和 984 轮开始用新学习率。可用 `--lr 5e-5` 复现另一组初始学习率，两个实验应使用独立目录。第 50 轮在同一验证集上的平均里程分别为 712.363 和 714.523 公里，正式作业继续使用 1e-4。

## 环境和数据

在 Linux x86_64 仓库根目录执行。新环境使用 Python 3.11，锁定 PyTorch 2.7.0+cu126、Triton 3.3.0、RL4CO 0.7.0 和 [RouteFinder 固定源码](rf-te-dependencies.md)。已有环境先运行验证命令，首次安装才需要运行安装脚本。

```bash
git clone --single-branch --branch rf-te git@github.com:WaitDumplings/EVRPTW-B.git EVRPTW-B-rf-te
cd EVRPTW-B-rf-te
conda activate maojie
# 在新建的独立 Python 3.11 环境中首次安装时执行
# bash scripts/rf_cus500/install.sh
python -m scripts.rf_cus500.verify

export DATA_ROOT="$PWD/.deps/EVRPTW-D"
python scripts/rf_cvrp/prepare_data.py --data "$DATA_ROOT" --size 500 1000 --splits train val test1 test2
```

已有数据时将 `DATA_ROOT` 改为包含 `index.parquet` 的目录。上述校验离线运行，缺文件时在同一命令后加 `--download` 可从 `MJayTang/EVRPTW-D` 固定 revision `4f76cb71fc8f922ee60809424663e0a9ffe0b664` 获取指定子集。只训练 Cus1000 可仅指定 `--size 1000`，省略 `--splits` 即为 train、val。两个规模四个 split 合计 5,600 份实例文件。

## 训练和恢复

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3
nvidia-smi --query-gpu=index,name,uuid,memory.free --format=csv
size=1000  # Cus500 作业设为 500
smoke="outputs/rf${size}-smoke"
run="outputs/rf${size}"
bash scripts/rf_cvrp/train.sh "$size" fresh --smoke --data "$DATA_ROOT" --out "$smoke"
bash scripts/rf_cvrp/train.sh "$size" resume --smoke --data "$DATA_ROOT" --out "$smoke"
cat "$smoke/last.json"
mkdir -p outputs
nohup bash scripts/rf_cvrp/train.sh "$size" fresh --data "$DATA_ROOT" --out "$run" > "$run.log" 2>&1 &
```

短测每次执行一步。恢复后 `updates=2`，Cus500 偏移为 104，Cus1000 为 48。检查 `run.json` 中四个不同 UUID、`status.json` 的分卡实例、参数变化与显存，以及 `smoke-validation.json`。正式训练单独使用空目录。每个进程只看到一张卡，梯度在最终微批后同步，各微批按实际实例数加权。原机 Cus500 使用卡序 `0,1,2,3`，Cus1000 使用 `0,1,3,2`。同一作业恢复时应保持可见卡的顺序。

停止或异常退出后，保持原作业的目录、数据和配置。确认旧进程组已退出，再执行以下命令。若指定了 `--pause-after 50`，会在验证和保存选模结果后退出，继续训练时去掉此参数。

```bash
nohup bash scripts/rf_cvrp/train.sh "$size" resume --data "$DATA_ROOT" --out "$run" >> "$run.log" 2>&1 &
```

断点包含策略、Adam、调度器、归一化、AMP 缩放器、各卡随机流和轮内游标。Cus500 每 10 次、Cus1000 每 3 次更新保存一次，两者在轮末都保存。恢复只读取同一作业的 `last.pt`。训练曲线见 `train_curve.csv`，验证曲线见 `val_curve.csv`。每个验证点保留权重和逐例记录。先按可行数选优，再在并列轮次的共同可行实例上比较平均道路里程，仍并列时选较早轮次。

## 优化及边界

- [共用训练循环](../../learning/rf_cvrp/train.py) 对齐分片、断点与选模。Cus500 在 rank 0 验证，Cus1000 按全局序号分给四卡，每卡 75 例，重排后校验 ID、城市、输入哈希及随机种子。
- [Cus1000 输入与回放](../../learning/rf_cus1000/fast_inputs.py) 预取下批并检查文件身份。CPU 在反向传播期间核查每个起点，Adam 更新前等待检查完成。AMP 发生溢出时按原随机流重做整批。
- [容量掩码](../../learning/rf_cus1000/capacity.py) 在 Triton 中合并访问标记、剩余容量和结束条件，保留 float64 需求和容差。训练时复用静态注意力键值，按显存占用[压缩掩码](../../learning/rf_cus1000/saved_mask.py)及[重算指针得分](../../learning/rf_cus1000/recompute.py)，反向传播复用前向动作。长轨迹还会将部分激活转存主机内存。掩码布局针对 1,000 个起点、1,001 个节点、8 个头和锁定的 CUDA 软件栈。
- 原机用相同输入和学习率对照 3 次更新，路线、奖励、梯度和优化器状态一致。后两步平均由 15.75 秒降至 10.49 秒，约缩短 33%。此结果限于该硬件和配置。

## 独立评测

以下命令读取本地可信且已完成训练的作业目录。先用 `val` 复核训练记录的前四个验证实例，再运行两个独立测试集。每张可见卡默认 1 个进程，原机全量测试用 8 个进程，CPU 回放用 16 个进程。按可用显存和 CPU 吞吐调整这两项。每个进程始终独立解码一个实例。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
eval_out="outputs/rf${size}-eval"
python -m learning.rf_cvrp.evaluate --run "$run" --data "$DATA_ROOT" --out "$eval_out" --splits val
python -m learning.rf_cvrp.evaluate --run "$run" --data "$DATA_ROOT" --out "$eval_out" \
    --splits test1 test2 --workers-per-gpu 8 --replay-workers 16
```

每组按城市、实例 ID 升序，从 0 编号，使用 `5678 + ordinal`。FP32 多起点贪心解码使用 8 个视图和全部客户起点。CPU 按原生顺序逐条回放候选，保留道路里程最短的可行方案。评测目录绑定作业与权重哈希。进程中断可重新执行同一命令，已完成的逐例文件会复用，所有入选路线在写汇总前重新回放。输出为各组的 `cases/`、`records.jsonl` 和 `summary.json`。

## 回归检查

```bash
python scripts/rf_cus1000/test_schedule.py
python scripts/rf_cus1000/test_kernels.py
CUDA_VISIBLE_DEVICES=0 python scripts/rf_cus1000/test_kernels.py --gpu
```

调度测试覆盖两种学习率、尾批权重、四卡分片、恢复游标和验证缓存。CUDA 测试对照原生指针的动作、对数概率、梯度和随机状态，另核对掩码打包与容量边界。两组四卡短测从零训练并恢复后，训练状态哈希及验证结果与整理前的同配置短测完全一致。正式训练和全量测试发生在代码整理之前，整理后的入口另以两份正式权重各复核了 4 个验证实例。
