# Cus100 单卡依赖环境

本机共用环境位于 `/data/Maojie/EVRPTW_DB/cus100-resource-env`。`native-gpu27/bin/python` 是 Python 3.11.11 venv，复用 `/home/npg/miniconda3/envs/fuN` 的 Torch 2.7.0+cu126。TensorDict 0.8.3、TorchRL 0.8.1 位于 venv。`native-gpu27-deps` 存放 RF 使用的 RL4CO 0.7.0 和 87 个配套发行包的实际文件。道路模型在其前方加入 `road-packages`，加载 RL4CO 0.6.0 及 MatNet 训练器需要的 pytz。两层均已复制软件包内容，全部符号链接最终指向持久路径。POMO 独立使用 `/home/npg/miniconda3/envs/maojie/bin/python`、Python 3.11.13 和 Torch 2.5.1+cu121。

本机 `pomo_rf.sh`、`road.sh` 默认使用上述位置。RF 可设 `RF_PYTHON`、`RF_DEPENDENCIES`；道路模型可设 `ROAD_GPU_ENV_ROOT`，或分别设 `ROAD_GPU_PYTHON`、`ROAD_GPU_PYTHONPATH`。公共读取器位置由 `gpu.sh` 设定。GPU UUID 和排他锁属于当前测量机。

## 在另一台兼容服务器上复建

用相同架构的 Linux、Python 3.11 和支持目标 CUDA 构建的 NVIDIA 驱动。先准备发布数据、指定提交的模型源码及已校验的权重，设置与目标主机匹配的 GPU UUID。完整的软件版本清单随回执保存在 `outputs/cus100-2080ti/pr/env-versions/`。`torch-base-versions.txt` 记录本机共享 Torch/CUDA 层；其余三个清单记录 venv、共享依赖目录及道路专用目录内的发行包。原测量机的源文件和二进制依赖目录可复制到同 ABI 的服务器，并在新路径重建 venv，避免绝对 shebang 指向原主机。

从包仓新装时，可按以下顺序准备两个独立依赖版本。命令中的 `dest` 可改成目标机路径。子目录安装使用 `--no-deps`，防止被覆盖的 RL4CO、TorchRL 以及 CUDA 版本被重新选择。请先将本报告的版本清单复制到新机器。

```bash
dest=/data/Maojie/EVRPTW_DB/cus100-resource-env
locks=outputs/cus100-2080ti/pr/env-versions
python3.11 -m venv "$dest/native-gpu27"
py="$dest/native-gpu27/bin/python"
"$py" -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
"$py" -m pip install tensordict==0.8.3 torchrl==0.8.1 astunparse==1.6.3 colorama==0.4.6 optree==0.15.0 six==1.17.0
"$py" -m pip install --no-deps --target "$dest/native-gpu27-deps" -r "$locks/shared-overlay-versions.txt"
"$py" -m pip install --no-deps --target "$dest/road-packages" -r "$locks/road-overlay-versions.txt"
```

完整 cross-host 新装需要目标平台有对应的 wheel 或编译工具。以上安装顺序为复建说明。本轮验收使用原机持久环境的两版 RL4CO、同权重十城 GPU 推理和共享路线回放。POMO 可另外建立 Python 3.11 venv，安装 Torch 2.5.1 的 CUDA 12.1 构建，以及 `environment-pomo.json` 中所列读数和作者 utils 所需的 NumPy、PyArrow、pandas、matplotlib、pytz 等依赖，然后设置 `POMO_PYTHON`。

运行 `bash learning/resources/road.sh rrnco cvrp --mode val --val-batch 1` 可复验道路环境。`bash learning/resources/pomo_rf.sh rf vrptw standard` 可复验 RF 的验证和短测。详细路径见 `pr/persistent-rf-imports.json`、`pr/persistent-road-imports.json`，迁移后的对照回执为 `pr/persistent-rf-vrptw.json` 和 `pr/persistent-rrnco-cvrp.json`。

同卡复验使用相同十城清单和作者权重。RF-TE VRPTW 各解码 8,000 个候选，RRNCO CVRP 各解码 8,080 个候选。两个环境生成的 20 份逐例回执均完全相同，包含候选统计、矩阵摘要、选中路线和物理里程。对照摘要及原始回执的相对路径见 `pr/persistent-equivalence.json`。
