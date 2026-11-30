# Learning baselines

三个视图读取同一个 EVRPTW-D Parquet。各模型的依赖环境可以分开安装，独立路线检查使用仓库根目录的 replay.py。测试微调使用 train 实例。一次反向传播只检查训练链路；样例路线用于调试。

## 作者源码

在仓库根目录运行。公开模型依赖固定到作者提交，EVRPTW_DB_ICLR 使用团队 GitHub 权限。权重文件由各自的发布地址获取。按需添加 --only POMO EVRPTW-D-HF 等名称。

```bash
python learning/fetch_sources.py --dest .deps/learning
export EVRPTWD_READER="$PWD/.deps/learning/EVRPTW-D-HF"
```

## POMO CVRP

使用作者 CVRP100 checkpoint。经纬度转为局部平面坐标后，两轴共用一个尺度；需求除以实例车辆容量。全部客户各作为一次首访，按原有向道路里程选择可行路线。训练测试从同一权重采样，使用组内平均道路成本作为 REINFORCE baseline，按投影坐标使用的同一长度尺度缩放优势值，并执行一次 Adam 更新。输出路线取自更新前的 rollout。

```bash
python learning/pomo_cvrp_smoke.py "$INSTANCE" --reader "$EVRPTWD_READER" --pomo .deps/learning/POMO --out outputs/pomo.json
python learning/pomo_cvrp_smoke.py "$INSTANCE" --reader "$EVRPTWD_READER" --pomo .deps/learning/POMO --train-step --out outputs/pomo-step.json
python replay.py --input "$INSTANCE" --routes outputs/pomo.json
```

本地 Chicago 回执见 [examples/learning-chicago](../examples/learning-chicago)。论文配置、来源和训练权重的身份须与各自运行记录配套使用。

## 其他模型

| 方法和问题 | 接入说明 |
|---|---|
| RouteFinder RF-TE，CVRP、VRPTW | [作者模型和时间尺度](rf/README.md) |
| RRNCO、RRNCO+RADAR，CVRP、VRPTW；MatNet+RADAR，CVRP | [有向道路模型](road/README.md) |
| Lin EVRPTW-RL、Chen DRL-TS、TERRAN，EVRPTW | [团队实现、权重和训练测试](ev/README.md) |

EV 接入包括保留电量边界测试。它检查到站恰好剩余 10 kWh、少 0.001 kWh，以及相同补电量在 10 kW 和 40 kW 两个站的充电时间。可用以下命令验证。

```bash
PYTHONPATH="$PWD:$PWD/.deps/learning/EVRPTW_DB_ICLR:$PWD/.deps/learning/EVRPTW_DB_ICLR/EVRPTW_Core" python -m pytest -q learning/ev/test_reserve.py
```

## 在服务器复核

将 INSTANCE 指向 Chicago train/Cus100 的 7e21cd8cd93f6dfcd657ca02.parquet（SHA-256 为 93b3344800a6c6ed37cdf736e18cff3b693efbb52f94a31ef480e77ce63f5f40）。在已设置 EVRPTWD_READER 的环境中执行：

```bash
python learning/verify_examples.py "$INSTANCE"
```

此命令逐份读取提交的路线，在原始 float64 道路矩阵上重新计算距离、可行性和客户覆盖。运行该检查只需要数据读取器、NumPy 和 PyArrow。RF-TE 和 RRNCO 的上游依赖不同，本地分别使用 rl4co 0.7.0 和 0.6.0 的 Python 3.11 环境。

## 论文与实现归属

| 配置 | 参考论文与作者来源 |
|---|---|
| POMO | [POMO](https://arxiv.org/abs/2010.16011) · [作者仓库](https://github.com/yd-kwon/POMO) |
| RF-TE | [RouteFinder](https://arxiv.org/abs/2406.15007) · [作者仓库](https://github.com/ai4co/routefinder) |
| RRNCO | [RRNCO](https://proceedings.iclr.cc/paper_files/paper/2026/file/9446c291a8744a125a0bda5b18f4d5a1-Paper-Conference.pdf) · [作者仓库](https://github.com/ai4co/real-routing-nco) |
| RRNCO+RADAR、MatNet+RADAR | [RADAR](https://proceedings.iclr.cc/paper_files/paper/2026/file/d28077e5ff52034cd35b4aa15320caea-Paper-Conference.pdf) · [作者仓库](https://github.com/yihang0410/RADAR) |
| Lin EVRPTW-RL | [论文](https://arxiv.org/abs/2010.02068)；本轮使用团队实现及论文中的求和聚合 |
| Chen DRL-TS | [论文](https://doi.org/10.1007/978-3-031-14714-2_25)；本轮使用团队带能耗边的硬约束阶段实现 |
| TERRAN | [论文](https://intra.engr.ucr.edu/~nyu/papers/2025-TERRAN.pdf) · [作者仓库](https://github.com/NanpengYu/TERRAN)；本轮使用团队更新后的 EVRPTW_DB_ICLR 实现 |

Chicago Cus100 本地共验证 11 个模型与视图组合，覆盖 8 个模型配置。CVRP 五项和 VRPTW 三项均严格加载发布权重，分别产生推理与单步训练回执。EVRPTW 三项使用随机初始化，产生梯度测试及更新后解码回执。19 份回执均通过原始实例独立回放。每份路线覆盖全部 100 位客户。这些结果用于接入调试。
