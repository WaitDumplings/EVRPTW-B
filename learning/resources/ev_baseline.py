"""Measure the paired greedy baseline adoption probe in the team trainers."""
from copy import deepcopy
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from ev_profile import native, read_case, sync


def measure(rec):
    cfg = rec.args
    is_lin = cfg.model == "lin"
    module = native(("EVRPTW_RL" if is_lin else "DRL_TS") + ".train")
    torch.manual_seed(cfg.seed)
    with patch.object(sys, "argv", [module.__file__, "--dataset-path", "public-manifest", "--output-dir", "/tmp"]):
        args = module.parse_args()
    if is_lin:
        policy = module.EVRPTWRLPolicy(embedding_dim=128, graph_aggregation="sum", structure2vec_rounds=3)
    else:
        policy = module.DRLTSPolicy()
    policy.to(cfg.device).eval()
    baseline = deepcopy(policy).eval()
    rec.config.update(probe_size=args.baseline_eval_size, based_on=module.__file__,
                      frequency_updates=100 if is_lin else 250, policy="random paired policy copies",
                      refresh_io="measured separately; examples are ordinarily retained across probes")
    for stage in (["lin"] if is_lin else ["soft","hard"]):
        for i in range(cfg.measured + 1):
            read = time.perf_counter()
            instances = [read_case(rec.rows[(i*13+j)%len(rec.rows)])[1] for j in range(args.baseline_eval_size)]
            read = time.perf_counter() - read
            sync(cfg.device)
            if cfg.device=="cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            kw = {} if is_lin else {"soft": stage=="soft"}
            a = module._greedy_costs(policy, instances, args, **kw)
            b = module._greedy_costs(baseline, instances, args, **kw)
            module.ttest_rel(a, b, alternative="less")
            sync(cfg.device)
            elapsed = time.perf_counter()-t0
            assert np.isfinite(a).all() and np.isfinite(b).all()
            rec.history.append(dict(stage=stage, warmup=i==0, seconds=elapsed, read_s=read,
                                    raw_instances=len(instances), paired_greedy_trajectories=2*len(instances),
                                    instance_ids=[inst.instance_id for inst in instances],
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated() if cfg.device=="cuda" else 0))
            rec.save(status="running")
