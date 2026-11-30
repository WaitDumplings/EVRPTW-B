"""Render the final report beside the JSON and CSV evidence."""
import csv
import json
from pathlib import Path

from budget import NAMES, main as budget, markdown
from measurements import OUT, ROOT, read

def csv_rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))

def main():
    budget()
    tables=(OUT/"tables.md").read_text()
    protocol=(ROOT/"learning/resources/protocol.zh-CN.md").read_text()
    protocol=protocol.split("## 输入与设备",1)[1].replace("(pomo_rf.md)","(../../learning/resources/pomo_rf.md)")
    sch=read(OUT/"schedule.json")
    scale={r['cards']:r['hours'] for r in sch['schedules']}
    slow,duration=max(sch['task_hours'].items(),key=lambda x:x[1])
    audit=read(OUT/"audit.json")
    b2=[r for r in audit["rows"] if r["group"]=="gpu_train_B2"]
    val=csv_rows("inference.csv")
    total=sum(int(r["total_candidates"]) for r in val)
    assert total==sum(int(r['feasible_candidates']) for r in val)
    records=[]
    resolved={}
    split={}
    for m in ("lin","chen","terran"):
        doc=read(OUT/f"ev/public-distance/{m}-trainval-b1-cuda.json")
        assert "verifier_time_source" in doc["config"]
        samples=[r for r in doc["trainer_rows"] if not r["warmup"]]
        assert len(samples)==10
        cases=[c for r in samples for c in r["cases"]]
        resolved[m]=(sum(c['replay']['valid'] for c in cases),sum(c.get('native_verified',False) for c in cases),sum(c.get('native_success_count',0)>0 for c in cases))
        standalone_doc=read(OUT/f"ev/public-distance/{m}-val-b1-cuda.json")
        assert standalone_doc["status"]=="complete" and "verifier_time_source" in standalone_doc["config"]
        standalone=standalone_doc["config"]
        separate=standalone.get("estimated_300_seconds",standalone.get("estimated_300_seconds_100_candidates"))
        records.append([NAMES[m],doc["config"]["decode"],samples[0]["candidates"],
            f"{resolved[m][0]}/10",f"{resolved[m][1]}/10",f"{resolved[m][2]}/10",f'{doc["config"]["random_initialization_seconds"]:.2f}',
            f'{sum(r["read_s"]+r["candidates_with_replay_s"] for r in samples):.2f}',
            f'{doc["config"]["estimated_300_seconds"]:.1f}',f'{separate:.0f}'])
    manifest=read(OUT/"manifest.json")
    ids=markdown(["开发城市","固定 val 实例 ID"],[(r['city'],r['instance_id']) for r in manifest['val']])
    costs=csv_rows("budget.csv")
    long_row=next(r for r in costs if NAMES[r["model"]]+"/"+r["view"].upper()==slow)
    timing_range=[duration+(float(long_row[k])-float(long_row["seconds_per_cycle"]))*int(long_row["scenario_examples"])/int(long_row["cycle_raw_instances"])/3600 for k in ("fastest_update_s","slowest_update_s")]
    paired=", ".join(f'{r["model"]} {r["mode"]} {r["scenario_paired_baseline_checks"]} × {float(r["paired_baseline_s"]):.2f}s' for r in costs if int(r["scenario_paired_baseline_checks"]))
    summary=f"""# EVRPTW-B Cus100 · RTX 2080 Ti 公平比较和资源报告

本轮在一台服务器的一张空闲 RTX 2080 Ti 上完成。固定 Chicago 实例的 19/19 份历史路线通过公共回放，最大里程偏差 0 米。八项作者权重在同一份十城验证集的 80/80 次尝试取得可行路线，{total:,} 个原生候选通过核对。训练收据保留不同真实实例的采样、反传和参数更新。正式长训、Test1/Test2 及 Cus500/1000 均留待后续安排。单卡短测结束后已释放 GPU 1。[释放回执](released.csv) · [释放后的计算进程](released-compute.csv)

按每个独立任务共 10 遍、每遍验证一次的预算，1、3、4 张 2080 Ti 分别约 **{scale[1]:.2f}、{scale[3]:.2f}、{scale[4]:.2f} 小时**。最长任务 **{slow}，约 {duration:.2f} 小时**。若只把该任务两次计时周期中的最快、最慢值分别用于全部更新，该任务约 {timing_range[0]:.2f}–{timing_range[1]:.2f} 小时；这个范围仅展示短测波动。1 卡数据为实测吞吐的外推，3、4 卡结果进一步假设各任务独立且单卡吞吐可保持。交付物包括 [完整批量阶梯](batch-sweep.csv)、[八项推理](inference.csv)、[各行预算](budget.csv) 及 [分卡明细](schedule.json)。
"""
    notes=f"""## 电动车训练期验证与独立评估

三种策略均从随机权重开始。十城使用与训练期一致的解码设置，记录读入、模型、候选核对与公共回放的总时间。最右列是另一套独立串行采样协议，按每城实测 2 个候选折算到每例 100 个，读取一次、候选耗时线性扩展。训练排期使用倒数第二列。早期硬掩码或软阶段物理违规分别保存在训练收据内。

{markdown(["模型","训练期解码","每例候选","公共回放","团队验证器","原生成功标志","初始化 s","十城实测 s","300例训练期验证 s 估","300例独立串行100候选 s 估"],records)}

Lin/Chen 的额外配对基线按实际触发频率计价，本次排期的次数与单次均值为 {paired}。正式排期中 Lin 前 32,000 个原始实例走 EMA、余下 68,000 个走冻结基线（本机推荐的两阶段每批均为 32）。模型参数保存在内存，单卡计时剔除预热、下载、安装和任何排队等待。TERRAN 的 B32、4 minibatch 在原生时间切片 64 和对照时间切片 4 下均出现长轨迹。两轮各 3,200 个候选，分别有 59、21 条达到 444 步上限。原生分块的 B32 峰值保留仅 2,200 MiB，限制来自轨迹终止。B16 两轮共 3,200 条均正常结束，预算采用此档。正式训练的检查点保存、恢复、跨卡 I/O 争用及训练后轨迹分布的变化均未实测。

## 原生训练路径与边界

八个作者权重均从源策略参数开始微调，优化器从新状态开始。MatNet 的作者训练器与适配循环在一批 200 条候选上给出相同动作和同一损失，但一次 Adam 后部分参数产生了浮点差异。预算采用作者 `ACVRPTrainer._train_one_batch` 的直接计时。[原生训练器对照](road/matnet-radar-cvrp-native.json) · [原生有效批 64](road/matnet-radar-cvrp-native-effective64.json)

RF-TE CVRP 直接 B256 在预热时显存不足；同模型 B128×2 完整更新覆盖 256 个不同实例。RF-TE VRPTW 直接 B256 成功，峰值保留约 9,090 MiB；推荐的 B128×2 在两视图都给长轨迹留下更多余量。训练权重、分视图验证、初始化和计时均分开，文件缓存自然预热。

## 两项影响公平性的修正

- RADAR 的原生解码器在有效批 64 的两个视图都出现过非有限梯度。VRPTW 故障批的 4,242,000 个实际解码值中，原 FP32 产生 2 个非有限值。训练专用的等价 `logaddexp` 写法全部有限，与原公式的 FP64 参考最大相差 6.685e−7。表中的“微调·稳定式”引用该变体；八项推理均使用原生解码。[完整诊断、原生成功和失败档](road/summary.json) · [训练实现和命令](../../learning/resources/road.md)
- 团队 EV 环境会把没有服务客户的充电往返计入已行驶里程，导出路线时会剔除这种行程。资源层记录真实行驶、剔除值和导出路线里程，以最后一项作为公共目标。两个真实训练实例的逐步对照保持相同动作、掩码和路线，分别扣回 304,345.394 和 527,093.992 米。另将同一张公开道路时间矩阵填入团队独立验证器实际读取的字段，避免其按 40 km/h 估算。8 个独立训练样本的目标或未折扣回报也按原始弧重新计算，Lin、Chen 两阶段和 TERRAN 的最大绝对误差约 1.35e−6（训练器量纲）。仅 `ev/public-distance/` 下、采用公共目标的最终记录进入预算。[双例回归](ev/public-distance/empty-trip-check.json) · [奖励核对](ev/public-distance/reward-check.json) · [验证器双时钟](ev/public-distance/verifier-matrix-check.json) · [电车最终回执](ev/public-distance)

## 每个计时档的审计口径

训练表的秒数、分配和保留显存均取预热后的整周期。道路模型训练表给出的实例/秒包含额外 CPU 审计，其方法专页另报截至 optimizer.step 的时间。详细 CSV 还给出最短/最长周期、计时更新数、计时原始实例数及包括预热的显存峰值。对于 TERRAN，完整更新周期从一批新实例读入开始，包含 100 轨迹采样和三遍 PPO；表中另列每周期的优化步数与每步的有效批。单遍估算都按新读入的原始实例计数。

基础 B2 批的两个不同 train 实例是 Chicago 的 `{manifest["train"][0]["instance_id"]}` 和 Dallas 的 `{manifest["train"][1]["instance_id"]}`。阶段切换后的实例 ID 也逐例保留。从每一族的真实 CUDA 批次取回动作后，另一个进程重开 Parquet，对逐例 ID、客户集合、每个有向弧的源矩阵摘要、奖励量纲及公共路线回放做了独立复核。审计含 {len(b2)} 个训练批内实例记录、80 个十城优胜路线记录。软阶段的硬回放结论也保留在回执内。[独立核验](audit.json)

## 固定的十城验证实例

{ids}
"""
    instructions="""## 复跑及原始回执

在本工作区根目录运行。先读取固定清单，模型测量使用单卡锁。GPU 的实际 UUID、模型依赖和权重下载位置分别见 [设备回执](environment.json)、[持久化环境与跨机安装](../../learning/resources/resource_env.md)、[固定作者版本](environment/sources.json)。逐模型测量的完整参数记录在每份 JSON 的 `command` 字段。公共数据、源文件指纹、显存遥测与计时结果均已保留。

```bash
python learning/resources/manifest.py
python learning/resources/pomo_rf_manifest.py
bash learning/resources/pomo_rf.sh pomo cvrp large
bash learning/resources/pomo_rf.sh rf vrptw accum
bash learning/resources/road.sh rrnco cvrp --mode train --batches 16 --accumulation 4 --out /tmp/rrnco-cus100-check.json
bash learning/resources/gpu.sh /home/npg/miniconda3/envs/maojie/bin/python learning/resources/ev_profile.py chen train --batch 2
bash learning/resources/gpu.sh /home/npg/miniconda3/envs/maojie/bin/python learning/resources/ev_profile.py terran train --batch 4 --ppo-minibatches 4
/home/npg/miniconda3/envs/maojie/bin/python learning/resources/audit_receipts.py
python learning/resources/ev_summary.py
python learning/resources/road_summary.py
python learning/resources/pomo_rf_summary.py
python learning/resources/render_report.py
```

[POMO/RF 各档命令](../../learning/resources/pomo_rf.md) · [RRNCO/RADAR/MatNet 各档命令](../../learning/resources/road.md) · [电车配置与复现命令](ev/README.md) · [电车各阶段训练与验证入口](../../learning/resources/ev_profile.py) · [回执索引](.)
"""
    (OUT/"REPORT.zh-CN.md").write_text("\n\n".join((summary,tables,notes,"## 输入与设备"+protocol,instructions))+"\n")

if __name__=="__main__":
    main()
