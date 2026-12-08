"""Measure the unmodified ACVRPTrainer._train_one_batch on release files."""
from pathlib import Path
import time

import torch


class AccumulatedModel:
    def __init__(self, model):
        self.module = model

    def __call__(self, state):
        return self.module(state)

    def __getattr__(self, name):
        return getattr(self.module, name)

    def zero_grad(self):
        # The enclosing update clears gradients once for all microbatches.
        pass


class AccumulatedAdam:
    def __init__(self, optimizer, model, accumulation):
        self.optimizer = optimizer
        self.model = model
        self.accumulation = accumulation
        self.count = 0

    def step(self):
        self.count += 1
        if self.count < self.accumulation:
            return
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.div_(self.accumulation)
        self.norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),float("inf"),error_if_nonfinite=True))
        probe = next(p for p in self.model.parameters() if p.grad is not None and p.grad.abs().max().item()>0)
        before = probe.detach().clone()
        self.optimizer.step()
        self.delta = float((probe-before).detach().abs().max())
        if self.delta <= 0:
            raise ValueError("native optimizer did not update probe parameter")


def original_update(runner, entries, microbatch, acc, train, all_replays):
    from ACVRPTrainer import ACVRPTrainer
    from road import audit, clock, load_view, memory, prepare

    if not train:
        raise ValueError("native training timing requires train mode")
    logs = []
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    author = ACVRPTrainer.__new__(ACVRPTrainer)
    author.model = AccumulatedModel(runner.policy)
    author.optimizer = AccumulatedAdam(runner.optimizer,runner.policy,acc)
    runner.optimizer.zero_grad(set_to_none=True)
    read_s = 0.
    rollout_s = 0.
    loss_sum = 0.
    raw_reward_sum = 0.
    for i in range(acc):
        group = entries[i*microbatch:(i+1)*microbatch]
        tick = clock()
        tasks = [load_view(Path(r["path"]),runner.view) for r in group]
        assert [t.info["instance_id"] for t in tasks] == [r["instance_id"] for r in group]
        read_s += clock()-tick
        tick = clock()
        fields = [prepare(t, runner.name, runner.view) for t in tasks]
        dist = torch.cat([f["distance_matrix"] for f in fields]).cuda()
        demand = torch.cat([f["demand"] for f in fields]).cuda()
        with torch.device("cuda"):
            author.env = runner.env_class(node_cnt=100,pomo_size=100)
            def load_release(batch_size):
                assert batch_size == len(group)
                author.env.load_problems_manual(dist,demand)
            author.env.load_problems = load_release
            score, loss = author._train_one_batch(microbatch)
            seq = author.env.selected_node_list
            native_cost = author.env._get_total_distance()
            units = torch.tensor([t.matrices["shortest_distance_m"].max() for t in tasks], device="cuda")
            metres = native_cost * units[:,None]
            assert abs(float(native_cost.min(1).values.mean()) - score) < 1e-5
            loss_sum += loss
            raw_reward_sum -= float(native_cost.detach().double().mean(1).sum())
        rollout_s += clock()-tick
        logs.append((tasks,group,seq.detach().cpu(),metres.detach().cpu()))
    end = clock()
    peaks = memory()
    records = []
    for tasks, group, seq, metres in logs:
        records.extend(audit(tasks,group,seq,metres,all_replays))
    return dict(batch=microbatch,accumulation=acc,instances=len(entries),seconds=end-start,
                rollout_seconds=rollout_s,read_seconds=read_s,replay_seconds=time.perf_counter()-end,
                grad_norm=author.optimizer.norm,sample_parameter_delta=author.optimizer.delta,
                loss=loss_sum/acc, loss_components={"reinforce_loss": loss_sum/acc},
                reward=raw_reward_sum/len(entries), instances_detail=records, **peaks)
