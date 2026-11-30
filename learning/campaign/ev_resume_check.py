"""Verify that a complete saved EV state and the parent RNG checkpoint reproduce the next update."""
import argparse
import io
import json
from pathlib import Path

import torch

from learning.campaign.ev import EVTrainer
from learning.campaign.worker import rng_state, set_rng


def check(method,device,manifest):
    torch.set_num_threads(1)
    train=json.loads(Path(manifest).read_text())["train"][:10]
    starts=2 if method=="terran" else 1
    model=EVTrainer(method+"-evrptw",1234,train,device=device,starts=starts)
    for epoch in (1,51) if method=="chen" else (1,):
        step=model.training_step
        metrics=model.update(train[step:step+2],epoch,step)
        assert metrics["optimizer_steps"]>=1 and metrics["parameter_delta"]>0
    case=model.validate(train[-1],5678)
    assert case["instance_id"]==train[-1]["instance_id"]
    saved=io.BytesIO()
    torch.save({"model":model.state_dict(),"rng":rng_state()},saved)
    step=model.training_step
    expected=model.update(train[5:7],52,step)
    restored=EVTrainer(method+"-evrptw",1234,train,device=device,starts=starts)
    saved.seek(0)
    checkpoint=torch.load(saved,weights_only=False)
    restored.load_state_dict(checkpoint["model"])
    set_rng(checkpoint["rng"])
    actual=restored.update(train[5:7],52,step)
    for k in ("loss","grad_norm","parameter_delta","instance_ids","truncated"):
        assert expected[k]==actual[k], (method,k,expected[k],actual[k])
    for left,right in zip(model.policy.parameters(),restored.policy.parameters()):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    print(json.dumps(dict(method=method,device=device,instances=actual["instance_ids"],optimizer_steps=actual["optimizer_steps"],
                          grad_norm=actual["grad_norm"],parameter_delta=actual["parameter_delta"],loss=actual["loss"],
                          replay=case["public_replay"],all_parameters_exact=True)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=["lin","chen","terran"])
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--manifest",default="outputs/campaign-v1/cus100-manifest.json")
    a=parser.parse_args()
    check(a.method,a.device,a.manifest)
