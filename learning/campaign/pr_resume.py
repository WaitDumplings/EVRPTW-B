"""Interrupt between two Cus500 updates and verify the next update after restoring all state."""
import argparse
import gc
import io
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from learning.campaign.pr import Trainer
from runtime import write_json


def rng():
    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()

def restore(s):
    py,np_state,cpu,gpu=s
    random.setstate(py);np.random.set_state(np_state)
    torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(gpu)

def serialize(x):
    stream=io.BytesIO()
    torch.save(x,stream)
    stream.seek(0)
    return stream

def main(job):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(1234);np.random.seed(1234);torch.manual_seed(1234)
    manifest=json.loads((ROOT/"outputs/campaign-v1/cus500-manifest.json").read_text())
    rows=manifest["train"]
    def model():
        t=Trainer(job,1234,rows,customers=500,starts=32)
        # A deliberately uneven RF 2+1 exercises the last accumulation group.
        t.microbatch=1 if job.startswith("pomo") else 2
        return t
    x=model()
    groups=([rows[0]],[rows[1]]) if job.startswith("pomo") else (rows[:3],rows[3:6])
    x.update(groups[0],1,0)
    checkpoint=serialize((x.state_dict(),rng()))
    first=x.update(groups[1],1,1)
    state1=x.state_dict()
    before={k:v.detach().cpu().clone() for k,v in state1["policy"].items()}
    ema1=state1.get("reward_normalizer")
    schedule1=state1["scheduler"]
    del x,state1
    gc.collect();torch.cuda.empty_cache()
    x=model()
    state,random_state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    x.load_state_dict(state);restore(random_state)
    second=x.update(groups[1],1,1)
    state2=x.state_dict()
    max_delta=max(float((before[k]-v.detach().cpu()).abs().max()) for k,v in state2["policy"].items())
    if first!=second or max_delta!=0 or schedule1!=state2["scheduler"] or ema1!=state2.get("reward_normalizer"):
        raise AssertionError(f"resumed model divergence: weight delta {max_delta}, stats {first} vs {second}")
    write_json(ROOT/f"outputs/campaign-v1/provenance/resume-{job}.json",
               dict(job=job,cus500_probe=True,diagnostic_starts=32,training_seed=1234,
                    deterministic_algorithms=True,cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                    visible_gpu=os.environ['CUDA_VISIBLE_DEVICES'],resume_after_update=1,
                    compared_next_update=second,scheduled_milestones=schedule1["milestones"],
                    reward_normalizer=ema1,parameter_max_abs_delta=max_delta,update_receipt_identical=True))
    print(job,"checkpoint/optimizer/scheduler/RNG exact")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("job");main(p.parse_args().job)
