# Cus500 资源与 Cus100 正式训练

本地工作区从验收提交 `ba8c62a51e1d772133a9c9f4fcebc9a415c78594` 派生。实验数据根目录由 `EVB_RELEASE` 指定，默认为工作区同级的 `EVRPTW-D-HF-public-release-v2`。将发布权重和固定的 native 源码按 [依赖说明](../resources/resource_env.md) 放入 `.deps/learning`。在另一台机器上可从同一基准提交应用本轮归档的 Git bundle 或 binary patch。Python 解释器、依赖根路径和三个设备 UUID 需要对应目标机器。训练和验证实例同时留存相对发布根目录的路径与 SHA-256。

原机训练 seed 是 1234，验证按固定清单行号使用 5678+i。逐遍使用独立 RNG 无放回洗牌，所有方法同遍顺序相同。每个更新写入 SQLite，保留源实例 ID、采样轨迹数、梯度和真实耗时；配对基线的额外推理单独记录。每 24 次更新及阶段边界原子写入 last，覆盖优化器、调度器、CUDA/CPU/Python/NumPy RNG、EMA、冻结基线与模型原生状态。异常会保存诊断、源实例和失败状态，再从最近完整检查点恢复。断电或程序失败后发生的额外重算会单独留痕。

每份验证 JSON 含原始节点路线、输入 SHA、可行性、米数和累计占卡时间。保留历次验证的不可变 checkpoint，并根据当时的最高可行数、全部并列者的共同可行集合及里程重新计算 best。最后按 epoch 打破平局。Chen 只将 51–100 遍中的已验证 checkpoint 送入最终选模，并留存第 50 遍切换点。Lin/Chen 选择的作者对应实现为原验收提交锁定的团队训练器，模型特有状态均随 last 保存。

从本工作区运行以下命令，结果写至 `outputs/campaign-v1`。Cus500 的事务按独立进程串行获取 GPU 1；各方法的 JSON 记录了具体参数及错误位置。

```bash
/home/npg/miniconda3/envs/maojie/bin/python -m learning.campaign.protocol
/home/npg/miniconda3/envs/maojie/bin/python -m learning.campaign.check_protocol
python -m learning.campaign.cus500_report
python -m learning.campaign.provenance
systemctl --user enable --now "$PWD/learning/campaign/evb-cus100-v1.service"
systemctl --user status evb-cus100-v1.service
```

每卡独立运行一个任务。A 专供 TERRAN；B 首先运行 Lin，C 首先运行 Chen。这两张卡之后按空闲顺序取八项微调。调度器每 10 秒检查子进程，进程故障会重试，同时调度其他任务。本地用户服务已配置退出登录及任务进程重启后的恢复。故障修订需要保存新提交、重新生成 provenance，然后由队列从 last 恢复；同一提交修复外部条件后，可在任务目录生成 `retry` 文件再次排队。

第 10 遍各自的简报及 TERRAN 的满 24 占卡小时 ETA 写入 `milestones`，完成后的 `training.csv`、`validation-curves.csv`、`ev-matched-hours.csv` 和 `FINAL.md` 通过所有任务的完成回执生成。每项 GPU 小时含该任务的初始化、训练、验证与检查点 I/O，按占卡的进程存活时间累计；异常退出至最后心跳之间有小量计时误差。EV 共同卡时取三个模型末次验证耗时的最小值，并分别选择不超过这一共同预算的最近一次已验证结果。

## 从 Git 包复建代码

在另一台机器克隆上述上游后，使用本轮 `provenance/current.json` 中记录的 SHA 选择同名的 `.bundle`，从验收提交开始导入。下面的 `BUNDLE` 为该文件的本地绝对路径。

```bash
git clone git@github.com:WaitDumplings/EVRPTW-B.git
cd EVRPTW-B
git checkout --detach ba8c62a51e1d772133a9c9f4fcebc9a415c78594
git bundle verify "$BUNDLE"
git fetch "$BUNDLE" HEAD
git checkout --detach FETCH_HEAD
```

部署数据集时逐条核对清单的相对路径和 SHA。使用 `learning/fetch_sources.py` 获取作者原始源代码，[POMO/RF 配置](../resources/pomo_rf.md)、[道路方法配置](../resources/road.md) 及 `provenance/weights.json` 给出权重匹配依据。已部署的空 GPU 由 `nvidia-smi` 的 UUID 决定，三张卡的绝对解释器路径、服务工作目录和 UUID 应对应目标服务器。原机环境清单在 `provenance/environment` 内。
