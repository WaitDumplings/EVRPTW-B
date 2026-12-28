"""Synchronous RF training over equal shards of original instances."""
from datetime import timedelta
import hashlib
import math

import torch
import torch.distributed as dist
from routefinder.models.reward_normalization import ExponentialMean

from learning.campaign.protocol import SEED
from learning.campaign.worker import seed_all


class GlobalMean(ExponentialMean):
    """One native EMA tick per synchronized microbatch, shared by all ranks."""

    def __init__(self, alpha, device, group):
        super().__init__(alpha)
        self.device = device
        self.group = group

    def update(self, new_vals, variant):
        # CVRP is the sole variant; even the last shard has the same number
        # of instances per worker, with one start per customer.
        if variant != "cvrp":
            raise ValueError(f"Unexpected RouteFinder variant {variant}")
        value = torch.tensor(new_vals.cvrp, dtype=torch.float64, device=self.device)
        dist.all_reduce(value, group=self.group)
        new_vals.cvrp = value.item() / dist.get_world_size(self.group)
        super().update(new_vals, variant)


class Workers:
    """The size-specific worker selects its trainer, optimizer schedule and memory budget."""
    customers: int
    trainer_type: type
    spill_mib: int

    def configure(self, trainer, args):
        """Optional per-size setup before sharing the normalizer and gradients."""

    def __init__(self, rank, world, cpu):
        self.rank = rank
        self.world = world
        self.device = "cpu" if cpu else "cuda:0"
        if not cpu:
            if torch.cuda.device_count() != 1:
                raise RuntimeError("Expected one visible GPU per worker")
            torch.cuda.set_device(0)
        if world > 1:
            # CPU control messages allow the other GPUs to idle during validation.
            dist.init_process_group("gloo", timeout=timedelta(hours=8))
            self.group = dist.group.WORLD if cpu else dist.new_group(backend="nccl")

    def gather(self, value):
        if self.world == 1:
            return [value]
        values = [None] * self.world
        dist.all_gather_object(values, value)
        return values

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def average_gradients(self, policy):
        # Identical policy graph on each rank. Reduce once per Adam step,
        # *after* weighting and accumulating all local microbatches.
        grads = [p.grad for p in policy.parameters() if p.grad is not None]
        flat = torch.cat([grad.reshape(-1) for grad in grads])
        dist.all_reduce(flat, group=self.group)
        flat.div_(self.world)
        for grad, part in zip(grads, flat.split([g.numel() for g in grads]), strict=True):
            grad.copy_(part.view_as(grad))

    def trainer(self, args, rows):
        seed_all(SEED)
        torch.use_deterministic_algorithms(True)
        trainer = self.trainer_type(
            "rf-cvrp", SEED, rows[self.rank::self.world], customers=self.customers, starts=self.customers,
            initialization="scratch", train_epochs=1000, device=self.device,
            microbatch=args.microbatch, accumulation=args.accumulation)
        # Scratch RF steps its scheduler per epoch, independent of a short final microbatch.
        steps = math.ceil(len(rows) / args.global_batch)
        trainer.config.update(updates_per_epoch=steps, total_updates=steps * 1000)
        self.configure(trainer, args)
        self.smoke = args.smoke
        if not isinstance(trainer.runner.optimizer, torch.optim.Adam) or trainer.runner.optimizer.state:
            raise RuntimeError("Expected a fresh Adam optimizer")
        if self.world > 1:
            trainer.normalizer = GlobalMean(trainer.normalizer.alpha, self.device, self.group)
            trainer.runner.model.normalization = trainer.normalizer
            trainer.runner.sync_gradients = self.average_gradients
        # Policy construction uses seed 1234 everywhere, sampling streams differ.
        seed_all(SEED + self.rank)
        return trainer

    def update(self, trainer, rows, epoch):
        if not rows or len(rows) % self.world:
            raise ValueError("RF-TE requires equal nonempty raw-instance shards")
        local = rows[self.rank::self.world]
        if self.device != "cpu":
            torch.cuda.reset_peak_memory_stats()
            trainer.runner.spill_limit = self.spill_mib * 2**20
            trainer.runner.spilled_bytes = 0
        receipt = trainer.update(local, epoch, trainer.training_updates)
        ids = receipt["instance_ids"]
        if ids != [r["instance_id"] for r in local] or receipt["feasible_candidates"] != self.customers * len(local):
            raise RuntimeError("Local replay or shard coverage mismatch")
        retries = receipt.get("precision_retries", {}).get("retries", 0)
        memory = {} if self.device == "cpu" else dict(
            allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            reserved_mib=torch.cuda.max_memory_reserved()/2**20,
            offloaded_mib=trainer.runner.spilled_bytes/2**20)
        stats = self.gather((ids, receipt["loss"], receipt["reward"], retries, receipt["parameter_delta"], memory))
        interleaved = [i for group in zip(*(s[0] for s in stats), strict=True) for i in group]
        if (interleaved != [r["instance_id"] for r in rows] or len(set(interleaved)) != len(rows)
                or len({s[3] for s in stats}) != 1):
            raise RuntimeError("Workers disagree on global batch or loss-scale retries")
        details = {}
        if self.smoke or self.customers == 1000:
            details.update(rank_ids=[s[0] for s in stats], rank_deltas=[s[4] for s in stats])
        if self.customers == 1000:
            details.update(rank_losses=[s[1] for s in stats], rank_rewards=[s[2] for s in stats],
                           grad_norm=receipt["grad_norm"], loss_scale=trainer.runner.scaler.get_scale())
        return dict(loss=math.fsum(s[1] for s in stats) / self.world,
                    reward=math.fsum(s[2] for s in stats) / self.world,
                    instances=len(rows), retries=retries, parameter_delta=receipt["parameter_delta"],
                    microbatches=receipt["microbatch_sizes"], memory=[s[5] for s in stats], **details)

    def verify_state(self, trainer):
        # Called at checkpoint boundaries. A divergent replica must never be
        # silently replaced by the rank-zero checkpoint on resume.
        state = trainer.state_dict()
        h = hashlib.sha256()

        def add(value):
            if torch.is_tensor(value):
                h.update(value.detach().cpu().contiguous().numpy().tobytes())
            elif isinstance(value, dict):
                for key, item in value.items():
                    add(key)
                    add(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    add(item)
            else:
                h.update(repr(value).encode() + b"\0")

        add(state)
        if len(set(self.gather(h.hexdigest()))) != 1:
            raise RuntimeError("Model, optimizer, scheduler, EMA or scaler state diverged")
        return h.hexdigest()
