# Learning baselines

三个视图读取同一个 EVRPTW-D Parquet。各模型的依赖环境可以分开安装，独立路线检查使用仓库根目录的 replay.py。测试微调使用 train 实例。一次反向传播只检查训练链路；样例路线用于调试。

## 作者源码

在仓库根目录运行。公开模型依赖固定到作者提交，EVRPTW_DB_ICLR 使用团队 GitHub 权限。权重文件由各自的发布地址获取。按需添加 --only POMO EVRPTW-D-HF 等名称。

```bash
python learning/fetch_sources.py --dest .deps/learning
export EVRPTWD_READER="$PWD/.deps/learning/EVRPTW-D-HF"
```

## POMO CVRP

使用作者 CVRP100 checkpoint。经纬度转为局部平面坐标后，两轴共用一个尺度；需求除以实例车辆容量。全部客户各作为一次首访，按原有向道路里程选择可行路线。训练测试从同一权重采样，使用组内平均道路成本作为 REINFORCE baseline，以本例最大 OD 距离缩放优势值，并执行一次 Adam 更新。输出路线取自更新前的 rollout。

```bash
python learning/pomo_cvrp_smoke.py "$INSTANCE" --reader "$EVRPTWD_READER" --pomo .deps/learning/POMO --out outputs/pomo.json
python learning/pomo_cvrp_smoke.py "$INSTANCE" --reader "$EVRPTWD_READER" --pomo .deps/learning/POMO --train-step --out outputs/pomo-step.json
python replay.py --input "$INSTANCE" --routes outputs/pomo.json
```

本地 Chicago 回执见 [examples/learning-chicago](../examples/learning-chicago)。论文配置、来源和训练权重的身份须与各自运行记录配套使用。
