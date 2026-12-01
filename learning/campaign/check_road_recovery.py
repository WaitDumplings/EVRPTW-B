"""Exercise an overflow after unscale, without allocating a training GPU."""
import json
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import road_recovery


def trial(failed_attempts):
    policy = torch.nn.Linear(2, 2)
    policy.register_buffer("calls", torch.zeros(()))
    policy.decoder = torch.nn.Identity()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    amp = torch.amp.GradScaler("cpu", init_scale=0.5)
    runner = SimpleNamespace(policy=policy, optimizer=opt, scaler=amp, fp32_train=False)
    adapter = SimpleNamespace(runner=runner, stable_training=False)
    def enable(compare_logits):
        adapter.stable_training = True
        policy.decoder.audit_stability = compare_logits
        policy.decoder.stability_stats = {}
    adapter.enable_stable_training = enable
    samples = []
    def update(runner, rows, micro, acc, train, all_replays, record_actions):
        policy.calls.add_(1)
        samples.append((torch.rand(()).item(), random.random(), np.random.rand()))
        assert policy.calls.item() == 1
        runner.optimizer.zero_grad(set_to_none=True)
        runner.scaler.scale(policy.weight.sum()).backward()
        if len(samples)<=failed_attempts:
            policy.weight.grad.fill_(float("inf"))
        runner.scaler.unscale_(opt)
        if not torch.isfinite(policy.weight.grad).all():
            raise road_recovery.road.GradientOverflow(dict(source_instances=1,trajectories=100,actions_sha256="fixture"))
        runner.scaler.step(opt)
        runner.scaler.update()
        return {}
    with patch.object(road_recovery.road, "one_update", update):
        try:
            rec = road_recovery.train_batch(adapter, [{}], 1, 1)
        except road_recovery.road.GradientOverflow:
            assert failed_attempts == 4 and not opt.state
        else:
            assert len(rec.get("precision_retries", []))==failed_attempts
            assert int(opt.state[policy.weight]["step"])==1
            assert (rec["training_precision"]=="float32")==(failed_attempts==3)
    assert len(set(samples))==1 and runner.scaler is amp and not runner.fp32_train
    return dict(failed_attempts=failed_attempts,attempts=len(samples),adam_steps=int(bool(opt.state)),
                identical_random_streams=True,final_amp_loss_scale=amp.get_scale())


if __name__=="__main__":
    print(json.dumps([trial(n) for n in range(5)]))
