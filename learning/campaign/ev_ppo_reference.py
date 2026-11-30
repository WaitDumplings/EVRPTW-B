"""Compare a complete campaign PPO cycle with the original team's trainer using identical public inputs."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import json

import numpy as np
import torch

from learning.campaign.ev import EVTrainer, read_case
from learning.resources.ev_distance import public_distance_contract


class Done(Exception):
    pass


def compare(device):
    torch.set_num_threads(1)
    rows=json.load(open("outputs/campaign-v1/cus100-manifest.json"))["train"][:4]
    pairs=[read_case(r) for r in rows[:2]]
    model=EVTrainer("terran-evrptw",1234,rows,device=device,starts=2)
    t=model.module
    cfg=deepcopy(model.cfg)
    cfg["training"].update(epochs=1,num_envs_per_gpu=2)
    cfg["data"].update(train_dataset_path="public-manifest",async_instance_prefetch=False)
    cfg["evaluation"].update(eval_path=None,eval_interval=0)
    captures=[]
    collect=t.collect_rollout
    def capture(*args,**kwargs):
        batch=collect(*args,**kwargs)
        captures.append({k:hashlib.sha256(getattr(batch,k).detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                         for k in ("actions","rewards","dones","valid","values","old_logprobs","trajectory_steps","rollout_budget_exhausted")})
        return batch

    params={}
    counter=0
    factory=t.build_adamw_optimizer
    def install(*args,**kwargs):
        opt=factory(*args,**kwargs)
        def hook(op, *_):
            nonlocal counter
            counter+=1
            if counter==6:
                params["native"]=[v.detach().cpu().clone() for g in op.param_groups for v in g["params"]]
                params["opt"]=deepcopy(op.state_dict())
                raise Done()
        opt.register_step_post_hook(hook)
        return opt
    class Pool:
        def __init__(self,**kwargs):
            self.offset=0
        def sample(self):
            inst=pairs[self.offset%2][1]
            self.offset+=1
            return inst
    with TemporaryDirectory() as tmp,public_distance_contract():
        cfg["output_dir"]=tmp
        with patch.object(t,"FixedDatasetInstancePool",Pool),patch.object(t,"build_adamw_optimizer",install),patch.object(t,"collect_rollout",capture):
            try:
                t.train_from_config(cfg,seed=1234,device=device)
            except Done:
                pass
    with patch.object(t,"collect_rollout",capture):
        measured=model.update(rows[:2],1,0)
    assert captures[0]==captures[1],(captures[0],captures[1])
    trained=[p.detach().cpu() for g in model.optimizer.param_groups for p in g["params"]]
    reference=params["native"]
    assert len(trained)==len(reference)
    max_error=max(float((p-q).abs().max()) for p,q in zip(trained,reference))
    for p,q in zip(trained,reference):
        torch.testing.assert_close(p,q,rtol=0,atol=0)
    native_state=params["opt"]["state"]
    current=model.optimizer.state_dict()["state"]
    for k,fields in native_state.items():
        for field,value in fields.items():
            torch.testing.assert_close(value,current[k][field],atol=0,rtol=0)
    receipt=dict(device=device, training_inputs=[r["instance_id"] for r in rows[:2]],starts=2,minibatches=2,ppo_epochs=3,optimizer_steps=counter,
                 trajectory_fields=captures[0],all_parameters_equal=True,max_parameter_error=max_error,adam_first_and_second_moments_equal=True,
                 training_loss=measured["loss"],native_entry="TERRAN.trainer.train_from_config",campaign_entry="learning.campaign.ev_ppo.ppo")
    print(json.dumps(receipt))
    Path("outputs/campaign-v1/provenance/ev/ppo-native-parity-"+device+".json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__);parser.add_argument("--device",default="cpu")
    compare(parser.parse_args().device)
