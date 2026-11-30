"""Validate raw Cus500 family summaries and write the single-card report before launch."""
import csv
import io
from .protocol import OUT, read, dump, digest, atomic, SIZES

def main():
    folder=OUT/"cus500"
    manifest=read(OUT/"cus500-manifest.json")
    assert len(manifest["train"])==80 and len({r["city"] for r in manifest["train"]})==10
    records=[row for kind in ("pr","road","ev") for row in read(folder/kind/"summary.json")]
    assert {r["job"] for r in records}==set(SIZES)
    assert len([r for r in records if r["job"]=="chen-evrptw"])>=2
    fields=("job","stage","conclusion","starts","microbatch","accum","seconds","instances_s","allocated_mib","reserved_mib","replay","limit","receipt")
    out=io.StringIO();writer=csv.DictWriter(out,fieldnames=fields,extrasaction="ignore");writer.writeheader()
    lines=["# Cus500 · RTX 2080 Ti 单卡资源短测","",
        f"固定 {len(manifest['train'])} 个公开 train 实例，每个开发城市 8 个；SHA-256 `{digest(OUT/'cus500-manifest.json')}`。单卡为物理 GPU 1，驱动 535.183.01、显存 11,264 MiB。每种方法均沿用已核验的环境和归一化；本文中的吞吐只计算原始实例。正式训练只安排 Cus100。","","| 模型 | 路径 | 结论 | 起点/轨迹 | 微批×累积 | 更新秒 | 实例/秒 | 峰值 MiB（分配/保留） |","|---|---|---|---:|---:|---:|---:|---:|"]
    def fmt(x,places=1):
        return "—" if x is None else (f"{x:.{places}f}" if isinstance(x,(int,float)) else str(x))
    details=[]
    for row in records:
        assert all(key in row for key in fields),row
        refs=row["receipt"] if isinstance(row["receipt"],list) else [row["receipt"]]
        assert all((folder/r).is_file() for r in refs),refs
        writer.writerow(row)
        lines.append(f"| {row['job']} | {row['stage']} | {row['conclusion']} | {fmt(row['starts'],0)} | {fmt(row['microbatch'],0)}×{fmt(row['accum'],0)} | {fmt(row['seconds'],3)} | {fmt(row['instances_s'],3)} | {fmt(row['allocated_mib'],0)}/{fmt(row['reserved_mib'],0)} |")
        links=" · ".join(f"[{r}]({r})" for r in refs)
        details.append(f"- **{row['job']} / {row['stage']}**　{row['replay']}。{row['limit']}。{links}")
    lines+=["","## 路线回放与限制","",*details,"","[共用实例清单](../cus500-manifest.json) · [逐档 CSV](resources.csv) · [原始测量](.)"]
    atomic(folder/"resources.csv",out.getvalue().encode())
    atomic(folder/"REPORT.md",("\n".join(lines)+"\n").encode())
    dump(folder/"summary.json",records)
    print(len(records),"measurement rows across 11 jobs")
if __name__=="__main__": main()
