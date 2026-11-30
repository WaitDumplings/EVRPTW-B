# RRNCO 与 RADAR 单例调试

在 benchmark 根目录运行。使用该仓库的 Parquet 读取器和 replay.py；所有方法输出原始节点序号的逐车路线，距离单位为米。每种方法单独启动进程，以加载相应作者仓库的 rrnco 模块。

```bash
python -m pip install rl4co==0.6.0 polyline orjson hydra-colorlog pyarrow
python learning/road/run.py --model rrnco-radar --view vrptw \
  --source ../RADAR --checkpoint ../RADAR/RRNCO_radar/checkpoints/radar/rcvrptw/epoch_199.ckpt \
  --instance "$INSTANCE" --out radar-vrptw.json
```

| 模型参数 | 视图 | --source | --checkpoint |
| --- | --- | --- | --- |
| rrnco | cvrp / vrptw | real-routing-nco | [作者模型库](https://huggingface.co/ai4co/rrnco/tree/main/checkpoints) 对应 rcvrp 或 rcvrptw 下的 epoch_199.ckpt |
| rrnco-radar | cvrp / vrptw | RADAR | RRNCO_radar/checkpoints/radar 对应视图下的 epoch_199.ckpt |
| matnet-radar | cvrp | RADAR | [作者 ACVRP 权重压缩包](https://github.com/yihang0410/RADAR/tree/main/Matnet_radar) 解压后的 checkpoint-2100.pt |

在同一命令加 `--train-step` 可采样一个多起点批次，以该实例内各起点的平均回报为 baseline，执行一次 Adam 更新。JSON 记录损失、裁剪前梯度范数和一个有梯度参数的最大变动，同时回放更新前采样的路线。这个开关用于检查训练链路，更新后的权重只在本进程内使用。默认运行冻结权重的贪心解码。MatNet 可在无权重时用 `--random-smoke` 验证接口。

RRNCO 和其 RADAR 版采用作者生成器的纬度、经度顺序和逐轴 min-max 坐标缩放。距离交给原环境逐例 min-max 归一化。以真实车辆容量统一缩放需求。VRPTW 将时刻平移至班次起点，再用实例最长有向弧行驶时间同时缩放时间窗、服务时间和弧行驶时间。MatNet 环境以实例最大弧长缩放真实道路距离，原模型保留矩阵标准化与 SVD 编码。真实距离和可行性始终由独立回放器检查。

RRNCO 使用原作者 Lightning checkpoint 格式，含序列化 Python 对象，仅加载可信作者文件。加载策略时严格匹配全部参数。调试固定单例、单种子、无增广。

Chicago 验证用 Python 3.11、RL4CO 0.6.0、Torch 2.15.0、TorchRL 0.15.0、TensorDict 0.15.6。用于推理的 RRNCO 权重经发布库的 Git LFS OID 与本地 SHA-256 逐文件核对。

| 问题 | 文件与发布版本 | SHA-256 |
|---|---|---|
| rCVRP | [epoch_199.ckpt](https://huggingface.co/ai4co/rrnco/blob/82fdd8bf721bcb5c77ada3ef439922f3446c839f/checkpoints/rcvrp/epoch_199.ckpt) | e4e3ce1356ee8cfc6d30f4c0c7780a215a81851c5849b067c2f5c569d4dcf5d0 |
| rCVRPTW | [epoch_199.ckpt](https://huggingface.co/ai4co/rrnco/blob/adaf653c459fd3fa71fee762f1c3ad6d7c6c05e2/checkpoints/rcvrptw/epoch_199.ckpt) | b1ff3191ee2f28c19e4807748b3c1b83522e1e96c6fb7bf9238442cf859464b3 |
