"""EVRPTW-D adapters around the accepted Lin, Chen and TERRAN rollout and loss implementations."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch

from learning.resources.ev_profile import OBJ, TEAM, as_legacy, audit, load_view, native
from learning.resources.ev_distance import public_distance_contract


def read_case(row):
    task = load_view(Path(row["path"]), "evrptw")
    inst = as_legacy(task)
    inst.raw["charging_policy"] = {"charging_power_derating_factor": 1.0}
    inst.raw["running_time_shortest_matrix_s"] = task.matrices["shortest_distance_time_s"]
    n = int(task.info["customer_count"])
    if inst.instance_id != row["instance_id"] or len(inst.customers) != n or n != row["n"]:
        raise ValueError("EV instance identity or customer count changed")
    return task, inst


class EVTrainer:
    def __init__(self, job, seed, train_rows, *, starts=None, device="cuda",
                 initialization="scratch", train_epochs=100, collection_batch=16,
                 ppo_update_instances=None, ppo_step_chunk_size=64, ppo_epochs=3):
        self.name = job.split("-")[0]
        if initialization != "scratch":
            raise ValueError("the EV training recipe requires random initialization")
        if train_epochs <= 0:
            raise ValueError("train_epochs must be positive")
        self.fixed_update_instances = ppo_update_instances is not None
        if ppo_update_instances is None:
            ppo_update_instances = 4
        if (min(collection_batch, ppo_update_instances, ppo_step_chunk_size, ppo_epochs) <= 0
                or collection_batch % ppo_update_instances):
            raise ValueError("positive PPO dimensions and equally sized instance minibatches are required")
        self.collection_batch = collection_batch
        self.ppo_update_instances = ppo_update_instances
        self.soft_end_epoch = 50  # explicit in the frozen Cus100 Chen configuration
        self.seed = seed
        self.device = device
        self.train_rows = train_rows
        self.row_by_id = {r["instance_id"]: r for r in train_rows}
        self.size = train_rows[0]["n"]
        self.charging_stations = pq.ParquetFile(train_rows[0]["path"]).metadata.num_rows - self.size - 1
        self.starts = (100 if self.name == "terran" else 1) if starts is None else starts
        self.stage = "initialization"
        self.training_step = 0
        self.baseline_generation = 0
        self.baseline_ids = []
        self.baseline_instances = None
        self.ema = None
        self.baseline = None
        self.probe_phase_start = 0
        self.last_pair_step = 0
        self.report_routes = False
        self.module = native({"lin": "EVRPTW_RL.train", "chen": "DRL_TS.train", "terran": "TERRAN.trainer"}[self.name])
        self.module.set_seed(seed)
        self.eval_module = native({"lin":"EVRPTW_RL.eval", "chen":"DRL_TS.eval", "terran":"TERRAN.eval_stage2"}[self.name])
        self.epoch_limit = train_epochs
        if self.name == "terran":
            self.cfg = self.module.load_config(TEAM/"EVRPTW_Benchmark/Reinforcement_Learning/TERRAN/configs/cus100_terran.yaml")
            self.cfg["objective"] = OBJ.copy()
            self.cfg["env"].update(matrix_mode="canonical", charging_mode="station_power_full")
            self.horizon = 444 if self.size == 100 else 4 * (1+self.size+self.size//10)
            self.cfg["training"].update(epochs=train_epochs, n_traj=self.starts, rollout_steps=self.horizon, num_minibatches=collection_batch // ppo_update_instances,
                                        ppo_update_epochs=ppo_epochs, ppo_step_chunk_size=ppo_step_chunk_size, gradient_accumulation_steps=1)
            self.cfg["training"].update(self.module.resolve_critic_stability_config(self.cfg["training"]))
            self.cfg["data"].update(num_customers=self.size, num_charging_stations=self.charging_stations, async_instance_prefetch=False)
            self.cfg["training"]["num_envs_per_gpu"] = collection_batch
            self.cfg["evaluation"].update(eval_batch_size=1,eval_n_traj=self.starts)
            self.policy = self.module.Agent(**self.cfg["model"],device=device).to(device)
            self.optimizer = self.module.build_adamw_optimizer(self.policy.parameters(),learning_rate=1e-4,weight_decay=0.,eps=1e-5)
            self.max_grad_norm = 1.
        else:
            with patch.object(sys,"argv",["ev-train","--dataset-path","manifest","--output-dir",".","--seed",str(seed),"--device",device]):
                self.args = self.module.parse_args()
            a = self.args
            a.batch_size = 32
            a.scale = f"Cus{self.size}"
            a.objective = OBJ.copy()
            a.epochs = train_epochs
            if self.name == "lin":
                self.module._configure_station_auxiliary(a)
                self.policy = self.module.EVRPTWRLPolicy(embedding_dim=a.embedding_dim, structure2vec_rounds=a.structure2vec_rounds,
                                                         graph_aggregation=a.graph_aggregation)
            else:
                self.module._configure_soft_auxiliary(a)
                self.policy = self.module.DRLTSPolicy(embedding_dim=a.embedding_dim,n_encode_layers=a.n_encode_layers,n_heads=a.n_heads,
                                                       nearest_neighbors=a.nearest_neighbors,tanh_clipping=a.tanh_clipping)
            self.module.configure_method_fields(a)
            self.policy.to(device)
            self.policy.activation_checkpoint_stride = a.activation_checkpoint_stride
            self.baseline = deepcopy(self.policy).eval().requires_grad_(False)
            self.optimizer = self.module.build_adamw_optimizer(self.policy.parameters(),learning_rate=a.learning_rate,weight_decay=a.weight_decay)
            self.max_grad_norm = a.max_grad_norm
            self._draw_baseline()
        # All three accepted trainers use a fixed LR. Save the explicit constant scheduler and its full budget.
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.0)
        self.config = dict(method=self.name, public_distance="customer_routes_v2",
                           validation_horizon=(180 if self.name=="terran" else 666) if self.size==100 else "size-scaled",
                           chen_stages={"soft":[1,self.soft_end_epoch],"hard":[self.soft_end_epoch+1,train_epochs]} if self.name=="chen" else None,
                           baseline_probe_sampler="train-only seeded no-replacement generation, extra exposures reported separately" if self.baseline is not None else None,
                           source="09ffe9dba09f9c21c70be3590e721b0a605ffec4",
                           init="random", optimizer="AdamW", lr=self.optimizer.param_groups[0]["lr"],
                           weight_decay=self.optimizer.param_groups[0]["weight_decay"], seed=seed, epochs=train_epochs,
                           scheduler="constant", train_starts=self.starts, eval_seed_base=5678, objective=OBJ,
                           trainer_config=self.cfg if self.name=="terran" else {k:v for k,v in vars(self.args).items() if isinstance(v,(int,float,str,bool))})

    def _draw_baseline(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,811,self.baseline_generation]))
        selected = rng.choice(len(self.train_rows),min(self.args.baseline_eval_size,len(self.train_rows)),replace=False)
        self.baseline_ids = [self.train_rows[i]["instance_id"] for i in selected]
        self.baseline_generation += 1
        self.baseline_instances = None

    def _pair(self, soft):
        self.stage = "baseline-probe"
        if self.baseline_instances is None:
            self.baseline_instances = [read_case(self.row_by_id[k])[1] for k in self.baseline_ids]
        self.policy.eval()
        kw = {"soft":soft} if self.name=="chen" else {}
        aa = self.module._greedy_costs(self.policy,self.baseline_instances,self.args,**kw)
        bb = self.module._greedy_costs(self.baseline,self.baseline_instances,self.args,**kw)
        if not np.all(np.isfinite(aa)) or not np.all(np.isfinite(bb)):
            raise ValueError("nonfinite paired-baseline cost")
        test = self.module.ttest_rel(aa,bb,alternative="less")
        prob = float(test.pvalue)
        accept = bool(aa.mean()<bb.mean() and np.isfinite(prob) and prob<self.args.baseline_alpha)
        ids = self.baseline_ids.copy()
        if accept:
            self.baseline.load_state_dict(self.policy.state_dict())
            self._draw_baseline()
        self.last_pair_step = self.training_step
        return dict(baseline_probe_ids=ids,baseline_replaced=accept,baseline_p=prob if np.isfinite(prob) else None)

    def state_dict(self):
        return dict(model=self.policy.state_dict(), optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                    baseline=None if self.baseline is None else self.baseline.state_dict(), ema=self.ema,
                    training_step=self.training_step, baseline_ids=self.baseline_ids.copy(), baseline_generation=self.baseline_generation,
                    last_pair_step=self.last_pair_step, probe_phase_start=self.probe_phase_start,config=self.config)

    def load_state_dict(self,state):
        if state["config"]!=self.config:
            raise ValueError("EV training configuration differs from checkpoint")
        self.policy.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.baseline is not None:
            self.baseline.load_state_dict(state["baseline"])
        for key in ("ema","training_step","baseline_ids","baseline_generation","last_pair_step","probe_phase_start"):
            setattr(self,key,state[key])
        self.baseline_instances = None

    def _optimizer_step(self):
        self.stage = "backward/optimizer"
        params = [p for p in self.policy.parameters() if p.grad is not None]
        grad = float(torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm,error_if_nonfinite=True))
        if grad == 0:
            raise FloatingPointError("all gradients zero before optimizer.step")
        # Adam's moment estimates and float32 rounding can leave a single tensor stationary.
        probe_index = torch.stack([p.grad.detach().abs().amax() for p in params]).argmax()
        before = [p.detach().clone() for p in params]
        self.optimizer.step()
        changes = torch.stack([(p.detach() - old).abs().amax() for p, old in zip(params, before)])
        delta, probe_delta = torch.stack([changes.amax(), changes[probe_index]]).tolist()
        if not np.isfinite(delta):
            raise FloatingPointError("nonfinite parameter change after optimizer.step")
        if delta == 0:
            raise FloatingPointError("optimizer.step changed no trainable parameter")
        if probe_delta == 0:
            probe = params[int(probe_index)]
            name = next(name for name, p in self.policy.named_parameters() if p is probe)
            self.stationary_probes.append(dict(optimizer_step=int(self.optimizer.state[probe]["step"]),
                tensor=name, changed_tensors=int(changes.count_nonzero()), checked_tensors=len(params),
                maximum_parameter_delta=delta))
        return grad,delta

    def _envs(self,instances,soft=False):
        if self.name=="lin":
            return self.module.make_envs(instances,n_traj=self.starts,info_level="light",objective_config=OBJ)
        return self.module._make_envs(instances,n_traj=self.starts,soft=soft,info_level="light",objective_config=OBJ,
                                     soft_violation_kwargs=self.module._soft_violation_kwargs(self.args))

    def _reinforce(self, tasks, instances, epoch, step):
        a = self.args
        soft = self.name=="chen" and epoch<=self.soft_end_epoch
        envs = self._envs(instances,soft)
        kw = dict(soft_constraints=soft,capacity_penalty=a.capacity_penalty,time_penalty=a.time_penalty,
                  energy_penalty=a.energy_penalty,**self.module._soft_violation_kwargs(a)) if self.name=="chen" else dict(station_visit_penalty=a.station_visit_penalty)
        kw.update(incomplete_penalty=a.incomplete_penalty,seed=self.seed+step+(1 if self.name=="lin" else 0),
                  max_steps=self.module._max_steps(envs))
        self.policy.train()
        self.stage = "encoding/decoding: actor rollout"
        actor=self.module.rollout(self.policy,envs,decode_type="sampling",**kw)
        warm=self.name=="lin" and step+1<=a.ema_warmup_steps
        baseline_truncated=0
        if warm:
            mean=float(actor.training_cost.mean().detach())
            self.ema=mean if self.ema is None else a.ema_decay*self.ema+(1-a.ema_decay)*mean
            baseline=torch.full_like(actor.training_cost,self.ema)
        else:
            self.stage="decoding: greedy baseline"
            with torch.no_grad():
                ref=self.module.rollout(self.baseline,self._envs(instances,soft),decode_type="greedy",**kw)
            baseline=ref.training_cost
            baseline_truncated=int(ref.rollout_budget_exhausted.sum())
        self.stage="training-reward/replay"
        cases=[]
        for i,(env,task,inst,info) in enumerate(zip(envs,tasks,instances,actor.infos)):
            case=audit(task,inst,info,env.unwrapped.get_routes()[0],0)
            if case["native_success"]:
                if not soft and not case["replay"]["valid"]:
                    raise ValueError(f"Native hard-feasible actor route failed public replay: {case['replay']}")
                if not case["distance_agrees"]:
                    raise ValueError("finished actor distance differs from its exported route")
                components=actor.training_cost_components
                extra=components["soft_auxiliary_total" if self.name=="chen" else "station_visit_penalty"][i,0]
                expected=case["road_route_m"]/(1000*env.unwrapped.reward_objective_scale)+float(extra)+float(components["incomplete_penalty"][i,0])
                if not np.isclose(float(actor.training_cost[i,0]),expected,rtol=2e-5,atol=1e-4):
                    raise ValueError("reconstructed EV actor cost disagrees with its training reward")
            cases.append(case)
        self.stage="backward"
        loss=((actor.training_cost-baseline).detach()*actor.log_likelihood).mean()
        if not torch.isfinite(loss): raise FloatingPointError(f"nonfinite {self.name} loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad,delta=self._optimizer_step()
        native_trunc=np.stack([env.unwrapped.truncated for env in envs]).astype(bool)
        horizon_trunc=actor.rollout_budget_exhausted.detach().cpu().numpy().astype(bool)
        # The actor sees the uncentered native cost before the EMA or frozen rollout baseline.
        actor_cost = float(actor.training_cost.detach().mean(dim=-1).mean())
        components = {key: float(value.detach().double().mean(dim=-1).mean())
                      for key, value in actor.training_cost_components.items()}
        components.update(reinforce_loss=float(loss.detach()), actor_cost=actor_cost,
                          baseline_cost=float(baseline.detach().mean()), log_likelihood=float(actor.log_likelihood.detach().mean()))
        return dict(optimizer_steps=1,grad_norm=grad,parameter_delta=delta,loss=float(loss.detach()),
                    loss_weight=len(instances),reward=-actor_cost,reward_weight=len(instances),
                    loss_components=components,
                    truncated=int((native_trunc|horizon_trunc).sum()),native_truncated=int(native_trunc.sum()),
                    rollout_budget_exhausted=int(horizon_trunc.sum()),truncation_overlap=int((native_trunc&horizon_trunc).sum()),
                    trajectories=int(actor.rollout_budget_exhausted.numel()),
                    train_stage="soft" if soft else ("hard" if self.name=="chen" else ("ema" if warm else "frozen")),
                    baseline_trajectories=0 if warm else len(instances),baseline_truncated=baseline_truncated,
                    replay_feasible=sum(c["replay"]["valid"] for c in cases),actor_success=sum(c["native_success"] for c in cases),
                    **({"cases":cases} if self.report_routes else {}))

    def update(self,rows,epoch,step):
        if step != self.training_step:
            raise ValueError(f"expected complete update {self.training_step}, received {step}")
        self.stage="input"
        if self.name == "terran" and len(rows) > self.collection_batch:
            raise ValueError("TERRAN training input exceeds configured rollout collection batch")
        learning_rate = self.optimizer.param_groups[0]["lr"]
        self.stationary_probes = []
        ids=[r["instance_id"] for r in rows]
        if len(set(ids))!=len(rows): raise ValueError("duplicate training instance in update")
        pairs=[read_case(r) for r in rows]
        tasks,instances=zip(*pairs)
        with public_distance_contract():
            if self.name=="terran":
                from learning.campaign.ev_ppo import ppo
                stats=ppo(self,tasks,instances,step)
            else:
                stats=self._reinforce(tasks,instances,epoch,step)
            self.training_step+=1
            if self.name=="lin":
                if self.training_step==self.args.ema_warmup_steps:
                    self.baseline.load_state_dict(self.policy.state_dict())
                elif self.training_step>self.args.ema_warmup_steps and self.training_step%self.args.baseline_eval_interval==0:
                    stats.update(self._pair(False))
            if self.name=="chen" and (self.training_step-self.probe_phase_start)%self.args.batches_per_epoch==0:
                stats.update(self._pair(epoch<=self.soft_end_epoch))
        if self.stationary_probes:
            stats["stationary_gradient_probes"] = self.stationary_probes
        stats["stage"] = stats["train_stage"]
        stats["learning_rate"] = learning_rate
        stats["instance_ids"]=ids
        return stats

    def end_epoch(self,epoch):
        extra={}
        if self.name=="chen" and epoch in (self.soft_end_epoch, self.epoch_limit):
            with public_distance_contract():
                if self.last_pair_step!=self.training_step:
                    extra=self._pair(epoch==self.soft_end_epoch)
            self.probe_phase_start=self.training_step
        self.scheduler.step()
        return extra

    @torch.no_grad()
    def validate(self,row,seed):
        with public_distance_contract():
            return self._validate(row,seed)

    def _validate(self,row,seed):
        self.stage="input"
        task,inst=read_case(row)
        m=self.eval_module
        self.policy.eval()
        self.stage="encoding/decoding: validation"
        if self.name=="terran":
            env=m.make_terran_env(instance=inst,n_traj=self.starts,reward_mode="distance",charging_mode="station_power_full",matrix_mode="canonical",info_level="full",objective_config=OBJ)
            horizon=180 if self.size==100 else int(1.8*self.size)
            res=m.rollout_eval_batch(self.policy,[env],decode_mode="sample",max_steps=horizon,device=self.device,seed=seed,include_routes=True,return_final_info=True)[0]
            info=res["_final_info"]
            horizon_trunc=np.asarray(info["rollout_budget_exhausted"],dtype=bool)
        else:
            env=self._envs([inst])[0]
            horizon=666 if self.size==100 else int(env.unwrapped.max_steps)
            kw={"soft_constraints":False} if self.name=="chen" else {}
            res=m.rollout(self.policy,[env],decode_type="greedy",max_steps=horizon,seed=seed,compute_log_likelihood=False,**kw)
            native("common.protocol_entrypoints")._finalize_validation_result([env],res)
            info=res.infos[0]
            horizon_trunc=res.rollout_budget_exhausted.detach().cpu().numpy()[0].astype(bool)
        self.stage="validation-replay"
        chosen,routes,verifier=m.select_min_verified_objective(inst,info,OBJ)
        case=audit(task,inst,info,routes,chosen)
        ok=bool(case["replay"]["valid"] and verifier["passed"] and case["native_success"])
        native_trunc=np.asarray(env.unwrapped.truncated,dtype=bool)
        reason = None if ok else (case["replay"].get("reason") or (str(verifier["violations"]) if not verifier["passed"] else "native trajectory did not terminate successfully"))
        return dict(instance_id=inst.instance_id, feasible=ok,distance_m=case["road_route_m"] if ok else None,routes=case["routes"],
                    reason=reason, native_success=case["native_success"],public_replay=case["replay"],native_verifier=bool(verifier["passed"]),
                    selected_candidate=int(chosen), candidates=len(info["success"]), truncated=int((native_trunc|horizon_trunc).sum()),
                    native_truncated=int(native_trunc.sum()),rollout_budget_exhausted=int(horizon_trunc.sum()),
                    truncation_overlap=int((native_trunc&horizon_trunc).sum()),
                    served=case["served"], horizon=horizon)


def build(job,seed,train_rows, **options):
    return EVTrainer(job,seed,train_rows, **options)
