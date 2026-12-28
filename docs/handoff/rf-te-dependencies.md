# RF-TE 代码与环境来源

## 实际训练路径

A6000 分工下的 Cus100 作业 `rf-cvrp-77416741006f4a10bd52521b944a9953` 由
`learning.scratch.launch.train_one(args, "rf-cvrp", 1)` 启动。原始版本为
`cus100-scratch-1k-v2`，提交 `209da9b29b043a60148549aa4810c13c283a71e0`。
第 269 轮从断点切换到 `08579d30f7cf20282f8b52cee8808554763f730e`，引入
AMP 梯度溢出恢复。两个检出在交接核对时均为干净工作树。本分支以原始发布版本为基线，
移植恢复提交中的 RF 训练代码与检查程序，共 4 个文件。原机器专用的 Cus100 启动与回执逻辑只用于追溯历史。

正式训练从 `learning/campaign/pr.py` 进入 `learning/resources/rf_batch.py`，
调用 RouteFinder 的 `RouteFinderPolicy` 和 `RouteFinderBase.shared_step`。
后者继承 RL4CO 的 POMO 和 REINFORCE。恢复逻辑位于
`learning/campaign/rf_recovery.py`。当缩放梯度溢出时，它降低 loss scale，
还原随机流与 reward 归一化状态，重算同一批，并核对动作、奖励和损失。
本分支扩展了同步多卡更新。各卡先归约缩放梯度，再执行检查、裁剪和 Adam 更新。

## 固定依赖

原运行使用 Linux x86_64、Python 3.11.11，在 `native-gpu27` 的
Python 模块搜索顺序中，RouteFinder 检出优先，其后是 `native-gpu27-deps`
和 EVRPTW-B 检出。下面的版本与文件指纹来自此顺序下实际解析的模块。

| 模块 | 来源和核对结果 |
| --- | --- |
| RouteFinder | [ai4co/routefinder 的固定提交](https://github.com/ai4co/routefinder/tree/cc3ab078650e8db62c0562a60f421defe38d5ae3)，0.4.0，原检出干净。通过 GitHub 构建的 wheel 与原目录中全部 46 个 Python 文件一致。 |
| RL4CO | PyPI `rl4co==0.7.0`，原安装中全部 237 个 Python 文件与发行包 RECORD 相符，wheel SHA-256 为 `79a2649e660cf5e24d58daff933158bb98b65449685da778b36c42c33109dbaf`。 |
| PyTorch | `torch==2.7.0+cu126`、`torchvision==0.22.0+cu126`、`tensordict==0.8.3`、`torchrl==0.8.1`。此 PyTorch 构建包含 RTX 2080 Ti 所需的 `sm_75`。 |
| 读取器 | 原始 EVRPTW-D-HF 提交 `f8fffc4e5d202c15a4e705656174e821eb4dfe74`。分支附带针对该发布格式的Cus500 和 Cus1000 共用的 CVRP 读取器，安装只需公开依赖。 |

[安装脚本](../../scripts/rf_cus500/install.sh) 在干净的 Python 3.11 虚拟环境中按
[锁文件](../../scripts/rf_cus500/requirements-cu126.txt) 安装实际生效的依赖。
锁文件把两个环境层合并，保留上层版本，使用软件包 SHA-256 固定具体构建。
`--no-deps` 使 pip 直接使用这份已展开的依赖集合，避免重新解析上游项目中的可选功能与训练工具。
本机原先直接导入 RouteFinder 源码。新机将该提交构建为 wheel，安装元数据额外声明的
`huggingface-hub[cli]` 及其依赖记入[补充锁文件](../../scripts/rf_cus500/requirements-routefinder.txt)。
安装器执行 `pip check` 和源码校验。可在仓库根目录重新运行
`python -m scripts.rf_cus500.verify`，检查实际导入路径、两个 Python 源码树的 SHA-256、
PyTorch 架构支持，以及从零构建的 1,677,824 个模型参数、500 或 1,000 个起点和空 Adam 状态。
该检查只用 CPU。

## 输入兼容性

[读取器](../../learning/rf_cvrp/reader.py) 从同一份实例 Parquet 校验
footer、原始节点和全尺寸有向距离矩阵。CVRP 投影保留 depot 和相应规模的全部客户的
`node_idx`，按原顺序截取未舍入的 float64 米数，并计算投影后的节点和矩阵哈希。
本机已对照原读取器逐例检查十城 2,000 个 train 和 300 个 val 实例。
全部实例的视图元数据、完整节点表和道路矩阵逐项一致，原始输入的
`solver_input_sha256` 与 `content_sha256` 均匹配发布索引。
