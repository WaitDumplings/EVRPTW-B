# Cus100 正式训练与 Cus500 短测的电动车接口

代码基准为 EVRPTW-B 的 `ba8c62a5` 和团队训练器 `EVRPTW_DB_ICLR@09ffe9dba09f9c21c70be3590e721b0a605ffec4`。三种策略使用随机初始化、同一读取器、公开的非对称道路距离与对应道路行驶秒数、原始节点编号及公共独立回放器。无客户的充电折返沿用上一轮的导出距离记账。训练中的原生目标依然包含本方法的辅助项。验证对每个实例使用固定种子并在原生候选筛选后再次进行公共回放。

| 模型 | 实际调用和更新 | 特有状态和短测设置 |
|---|---|---|
| Lin | `EVRPTW_RL.train.make_envs/rollout`、三层 sum Structure2Vec、一个采样轨迹，组外冻结或 EMA 基线，AdamW 1e−3、wd .01、裁剪 2 | 第 1–1,000 个完整更新使用 EMA，随后采用独立冻结贪心模型，每 100 个更新触发原生64实例 paired greedy检验。保存 EMA 数值、冻结模型、基线训练实例 ID 与抽样代次。Cus500 B1 测冻结基线的完整更新。新 EMA 在首次 B1 更新中优势恒为零。 |
| Chen | `DRL_TS.train._make_envs/rollout`，复用相应软环境/硬掩码和原生罚项，每实例一条采样及一条贪心基线，AdamW 1e−4、wd .01、裁剪 1 | 第 1–50 遍软约束，第 51–100 遍硬约束。每 250 个更新对独立的64个 train 实例作 paired greedy 比较，阶段末若有剩余更新也比较。软阶段的物理违规保留为训练观测。 |
| TERRAN | `TERRAN.trainer.make_terran_env/collect_rollout/compute_returns/evaluate_policy_loss`，AdamW 1e−4、eps 1e−5、零权重衰减、裁剪 1，gamma .99 | Cus100 每次从16个已登记的不同实例各采样100轨，444步上限，4个 minibatch、时间切片64、3遍PPO、12次独立 optimizer.step。每步覆盖4个原始实例。所有候选计入轨迹分母。每次完整更新记录底层环境截断、采集器触顶（含原生 environment_step_limit）、二者交集和并集；累计截断数采用并集。 |

单周期 TERRAN 直接用 `trainer.collect_rollout` 采集 on-policy 的动作、旧策略对数概率、价值、奖励、终止与有效转换掩码；按原生折扣计算 returns，再在有效转换上归一化 advantage。三遍 PPO 分别洗牌采集的环境下标，对每个 minibatch 调用 `trainer.evaluate_policy_loss` 重编码固定静态图并计算原生 clipped policy loss、value loss 与 entropy。每个时间切片的反向按有效转换数占该 minibatch 的比例加权，同一 minibatch 只裁剪、AdamW 更新一次。每轮的轨迹只计一次实例曝光。自然终止失败与触顶保留在 rollout；成功完整候选接受距离与未折扣回报核对。未完成的路线保留原生失败/截断、奖励与有效转换，验证不计为成功。Cus500 将 Cus100 训练步限按客户量级放大，固定 2,204 步，验证 900 步；实际 Cus500 路网含 500 客户、30 站、1 个仓库。Cus100 仍是训练 444、验证 180。

Cus500 首批回执的 TERRAN 配置中曾录入合成数据生成器默认站数 50。三个方法的实际测量均直接从固定 Parquet 传入完整 531 节点，读取器不调用生成器。最终接口从文件元数据读取 30 个站。TERRAN B2 两次计时采集的最长轨迹均为 2,124 步，对应底层环境原生步限。两次共 339/400 轨结束在该步限，并同时计入 environment truncation 与 rollout budget exhausted。每条在总截断数中只计一次。

三种训练器与验收版本相同使用固定 LR，排期上限从开始设为 100 遍。checkpoint 的 `model_and_optimizer` 包含策略、优化器、显式常数调度器、EMA/冻结策略状态、基线样本和步序；正式 worker 另行保存 Python、NumPy、PyTorch 与 CUDA 的随机状态和 epoch 内游标。

```bash
env CUDA_VISIBLE_DEVICES= /home/npg/miniconda3/envs/maojie/bin/python -m learning.campaign.ev_ppo_reference
env CUDA_VISIBLE_DEVICES= /home/npg/miniconda3/envs/maojie/bin/python -m learning.campaign.ev_resume_check chen
bash learning/campaign/ev_probe500.sh terran
python learning/campaign/ev_probe_summary.py --finalize
```

两个实际 Cus100 train 实例、两个轨迹的 CPU 对照中，直接运行团队 `TERRAN.trainer.train_from_config` 直至完整 6 个 AdamW 步，与接入的单周期方法逐字段生成相同的轨迹（动作、奖励、终止掩码、旧策略对数概率及价值均有 SHA）。训练后的参数最大绝对误差为 0，AdamW 全部第一/第二阶矩都逐位相等。三种方法也分别将整套状态及 RNG 序列化后恢复，下一步全部参数与不中断路径逐位相等。见 [原生 PPO 对照](../../outputs/campaign-v1/provenance/ev/ppo-native-parity-cpu.json) · [续跑回执](../../outputs/campaign-v1/provenance/ev)。
