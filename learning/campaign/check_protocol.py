"""Check tie selection, deterministic exposure, tail batches and checkpoint identity."""
import os
import tempfile
from pathlib import Path

import torch

from .protocol import SIZES,epochs,validations,permutation
from .worker import choose_best, write_checkpoint, alias

def records(valid):
    return [dict(instance_id=i,feasible=i in valid,distance_m=valid.get(i)) for i in "abcd"]

def main():
    tied={0:records({"a":2,"b":40,"d":1}),2:records({"a":1,"b":40,"c":1}),4:records({"a":1,"d":9,"c":60})}
    result=choose_best(tied)
    assert result["epoch"]==2 and result["common_ids"]==["a"]
    assert choose_best({0:records({"a":1}),2:records({"b":1})})["epoch"]==0
    assert choose_best({0:records({"a":1}),2:records({"a":1,"b":99})})["epoch"]==2
    assert choose_best({2:records({}),0:records({})})["epoch"]==0
    for j,(m,a) in SIZES.items():
        expected=validations(j)
        assert len(expected)==(55 if epochs(j)==100 else 16)
        order=permutation(10000,1)
        assert order==permutation(10000,1) and order!=permutation(10000,2)
        batch=[order[i:i+m*a] for i in range(0,len(order),m*a)]
        assert len(set(sum(batch,[])))==10000 and all(len(b)<=m*a for b in batch)
    with tempfile.TemporaryDirectory() as work:
        p=Path(work)
        write_checkpoint(p/"last.pt",{"v":1})
        alias(p/"last.pt",p/"epoch.pt")
        alias(p/"epoch.pt",p/"best.pt")
        alias(p/"epoch.pt",p/"best.pt")
        write_checkpoint(p/"last.pt",{"v":2})
        assert torch.load(p/"best.pt",weights_only=True)["v"]==1 and torch.load(p/"last.pt",weights_only=True)["v"]==2
    print("PASS common-set selection including epoch zero and empty/equal ties; 11 schedules, exact epoch permutations and tail; atomic snapshot aliases")
if __name__=="__main__": main()
