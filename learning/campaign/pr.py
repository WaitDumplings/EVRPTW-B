"""Formal POMO and RF-TE adapters for the released road-view data."""
import math
import os
from pathlib import Path

import torch

from adapters.paths import DEPS
from learning.resources.pomo_batch import PomoRunner
from learning.resources.pomo_rf_measure import check_batch
from learning.resources.rf_batch import RfRunner
from learning.campaign.rf_recovery import effective_batch
from runtime import file_hash, load_view


PUBLISHED = {
    "pomo": ("POMO/NEW_py_ver/CVRP/POMO/result/saved_CVRP100_model/checkpoint-30500.pt",
             "d7a08f6115623eba15cf789db85c0356107178927724815f456188aa075d5ce8"),
    "rf": ("checkpoints/routefinder/100/rf-transformer.ckpt",
           "eb09cee46108bac04012c2702f7cd4aac64341064167363255f02f2e63167f90"),
}


class Trainer:
    def __init__(self, job, seed, train_rows, customers=100, starts=None, train_epochs=30, initialization="transfer",
                 *, device="cuda", microbatch=None, accumulation=None):
        model_name, self.view = job.split("-")
        self.job = job
        self.starts = customers if starts is None else starts
        self.microbatch = microbatch if microbatch is not None else (64 if model_name == "pomo" else 128)
        self.accumulation = accumulation if accumulation is not None else (1 if model_name == "pomo" else 2)
        self.seed = seed
        self.training_updates = 0
        self.current_stage = "weight_load"
        relative, weight_sha256 = PUBLISHED[model_name]
        self.initialization = initialization
        if initialization == "transfer" and file_hash(DEPS / "learning" / relative) != weight_sha256:
            raise ValueError(f"{model_name} differs from the accepted author checkpoint")
        cls = PomoRunner if model_name == "pomo" else RfRunner
        self.runner = cls(DEPS / "learning", self.view, device, customers=customers, starts=self.starts, initialization=initialization)
        self.policy = self.runner.model if model_name == "pomo" else self.runner.policy
        self.normalizer = None if model_name == "pomo" else self.runner.model.normalization
        self.source_epochs = 8100 if model_name == "pomo" else 300
        self.source_milestones = [8001,8051] if model_name == "pomo" else [270,295]
        updates_per_epoch = math.ceil(len(train_rows) / (self.microbatch * self.accumulation))
        # POMO steps before training its milestone epoch. RF uses Lightning's end-of-epoch convention.
        elapsed = [m-1 if model_name=="pomo" else m for m in self.source_milestones]
        total_updates = train_epochs * updates_per_epoch
        milestones = [math.ceil(i*total_updates/self.source_epochs) for i in elapsed]
        self.schedule_per_update = initialization == "transfer"
        if self.schedule_per_update:
            schedule = milestones
        else:
            # Stepping at the end of epoch 8000 is equivalent to POMO's pre-epoch-8001 decay.
            # Lightning RF milestones are end-of-epoch steps.
            schedule = elapsed
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.runner.optimizer, milestones=schedule, gamma=0.1)
        self.config = dict(**self.runner.config, author_epochs=self.source_epochs,
                           author_milestones=self.source_milestones,
                           scheduler_unit="update" if self.schedule_per_update else "completed epoch",
                           scheduled_after_updates=milestones if self.schedule_per_update else None,
                           scheduled_after_epochs=None if self.schedule_per_update else schedule,
                           updates_per_epoch=updates_per_epoch, total_updates=total_updates, gamma=0.1,
                           customer_count=customers, initialization=initialization,
                           reward_definition="negative native directed-road distance / per-instance metre scale; no penalty",
                           model_sha256=weight_sha256 if initialization=="transfer" else None,
                           author_checkpoint=str(self.runner.checkpoint) if initialization=="transfer" else None, seed=seed,
                           deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                           cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
        self.runner.optimizer.register_step_pre_hook(self._before_step)
        self.policy.encoder.register_forward_pre_hook(lambda *args: self.stage("encoding"))
        self.policy.encoder.register_forward_hook(lambda *args: self.stage("decoding"))

    def stage(self, name):
        self.current_stage = name

    def _before_step(self, optimizer, args, kwargs):
        self.stage("optimizer_step")
        if self.normalizer is None:
            # Native POMO performs optimizer.step inside its own rollout function.
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), math.inf, error_if_nonfinite=True)

    def _read(self, rows):
        self.stage("input_adapter")
        tasks=[]
        for row in rows:
            path=Path(row["path"])
            if file_hash(path)!=row["sha256"]:
                raise ValueError(f"source checksum mismatch: {row['instance_id']}")
            task=load_view(path,self.view)
            if task.info["instance_id"]!=row["instance_id"] or task.info["customer_count"]!=self.config["customer_count"]:
                raise ValueError(f"unexpected published input: {row['instance_id']}")
            tasks.append(task)
        return tasks

    def _batch(self, rows, train, part=0, parts=1, weight=1.0):
        tasks=self._read(rows)
        if self.normalizer is None:
            actions,rewards,scales,stats=self.runner.batch(tasks,train)
        else:
            actions,rewards,scales,stats=self.runner.batch(tasks,train,parts,part,loss_weight=weight)
        self.stage("road_replay")
        if train:
            # All starts from the same raw instance are a single observation.
            stats["reward"] = float(rewards.mean(axis=1, dtype="float64").mean())
        cases=check_batch(tasks,rows,actions,rewards,scales,best_feasible=not train and self.initialization=="scratch")
        return cases,stats

    def update(self, rows, epoch, step):
        if not rows or len(rows)>self.microbatch*self.accumulation or step!=self.training_updates:
            raise ValueError(f"invalid optimizer boundary: {len(rows)} rows, step {step}, state {self.training_updates}")
        groups=[rows[i:i+self.microbatch] for i in range(0,len(rows),self.microbatch)]
        lr=self.runner.optimizer.param_groups[0]["lr"]
        def collect():
            stats=[]
            solved=[]
            for part,group in enumerate(groups):
                cases,update=self._batch(group,True,part,len(groups),len(group)/len(rows))
                if any(case["feasible_candidates"]!=self.starts for case in cases):
                    raise ValueError("native training produced an infeasible candidate")
                if not math.isfinite(update["loss"]):
                    raise ValueError("nonfinite training loss")
                should_step=part+1==len(groups)
                if update.get("optimizer_step",True)!=should_step:
                    raise RuntimeError("premature optimizer step")
                solved.extend(cases)
                stats.append(update)
            return stats,solved
        recovery = None
        if self.normalizer is None:
            stats,solved=collect()
        else:
            (stats,solved),recovery=effective_batch(self,rows,collect)
        finish=stats[-1]
        if not all(math.isfinite(finish[k]) and finish[k]>0 for k in ("grad_norm","parameter_delta")):
            raise FloatingPointError(f"invalid complete optimizer update {finish}")
        if self.schedule_per_update:
            self.scheduler.step()
        self.training_updates+=1
        loss = math.fsum(x["loss"]*len(g)/len(rows) for x,g in zip(stats,groups))
        components = {"reinforce_loss": loss}
        if self.normalizer is not None:
            components = {k: math.fsum(x[k]*len(g)/len(rows) for x,g in zip(stats,groups))
                          for k in ("reinforce_loss","bl_loss")}
        receipt = dict(instance_ids=[x["instance_id"] for x in solved],optimizer_steps=1,
                    stage="train", learning_rate=lr, reward=math.fsum(x["reward"]*len(g)/len(rows) for x,g in zip(stats,groups)),
                    loss_components=components, loss_weight=len(rows),
                    grad_norm=finish["grad_norm"],parameter_delta=finish["parameter_delta"],loss=loss,
                    truncated=0,trajectories=sum(x["candidates"] for x in solved),lr=lr,
                    microbatch_sizes=[len(g) for g in groups],training_augment=1,
                    replayed_instances=len(solved),feasible_candidates=sum(x["feasible_candidates"] for x in solved),
                    max_reward_error_m=max(x["max_reward_error_m"] for x in solved),
                    distance_sum_m=sum(x["replay"]["distance_m"] for x in solved))
        if recovery is not None:
            receipt["precision_retries"] = recovery
        return receipt

    def validate(self, row, seed):
        # Outer driver isolates RNG and applies the prescribed per-instance seed.
        try:
            cases,_=self._batch([row],False)
        except ValueError as exc:
            if str(exc) not in ("native RF forced first starts include an infeasible customer",
                                "unserved customer cannot be served from depot","forced POMO start exceeds capacity"):
                raise
            return dict(instance_id=row["instance_id"],feasible=False,distance_m=None,routes=[],reason=str(exc))
        item=cases[0]
        return dict(instance_id=row["instance_id"],sha256=row["sha256"],feasible=item["feasible"],
                    distance_m=item["replay"]["distance_m"] if item["feasible"] else None,
                    routes=item["route"],reason=None if item["feasible"] else "native augmented winner violates source constraints",
                    candidates=item["candidates"],feasible_candidates=item["feasible_candidates"],
                    max_reward_error_m=item["max_reward_error_m"],matrix_sha256=item["matrix_sha256"],
                    seed=seed,augment=8,starts=self.starts)

    def end_epoch(self, epoch):
        if not self.schedule_per_update:
            self.scheduler.step()
        return dict(epoch=epoch,updates=self.training_updates,lr=self.runner.optimizer.param_groups[0]["lr"])

    def state_dict(self):
        result=dict(policy=self.policy.state_dict(),optimizer=self.runner.optimizer.state_dict(),
                    scheduler=self.scheduler.state_dict(),updates=self.training_updates,config=self.config,initialization=self.initialization)
        if self.normalizer is not None:
            result.update(amp_scaler=self.runner.scaler.state_dict(),reward_normalizer=dict(
                t=self.normalizer.t,alpha=self.normalizer.alpha,norm_vals=dict(vars(self.normalizer.norm_vals))))
        return result

    def load_state_dict(self, state):
        if self.initialization != state.get("initialization","transfer"):
            raise ValueError("checkpoint initialization differs")
        if {k:v for k,v in state["config"].items() if k!="author_checkpoint"} != {
                k:v for k,v in self.config.items() if k!="author_checkpoint"}:
            raise ValueError("checkpoint configuration differs")
        self.policy.load_state_dict(state["policy"],strict=True)
        self.runner.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.training_updates=state["updates"]
        if self.normalizer is not None:
            self.runner.scaler.load_state_dict(state["amp_scaler"])
            values=state["reward_normalizer"]
            if set(values["norm_vals"])!=set(vars(self.normalizer.norm_vals)):
                raise ValueError("RF EMA variant set changed")
            self.normalizer.t=values["t"]
            self.normalizer.alpha=values["alpha"]
            for key,val in values["norm_vals"].items():
                setattr(self.normalizer.norm_vals,key,val)


def build(job, seed, train_rows, *, initialization="transfer", train_epochs=None):
    if job not in ("pomo-cvrp","rf-cvrp","rf-vrptw"):
        raise ValueError(job)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    budget = train_epochs if train_epochs is not None else (1000 if initialization=="scratch" else 30)
    return Trainer(job,seed,train_rows,initialization=initialization,train_epochs=budget)
