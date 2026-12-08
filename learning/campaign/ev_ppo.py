"""One native TERRAN sampling + complete three-pass PPO cycle for an explicit batch of source instances."""
import time

import numpy as np
import torch

from learning.resources.ev_profile import OBJ, audit
from replay import InvalidRoute,evaluate


def ppo(trainer, tasks, instances, step):
    t = trainer.module
    cfg = trainer.cfg
    seed = trainer.seed + (step+1)*100000
    torch.manual_seed(seed)
    trainer.policy.train()
    envs=[t.make_terran_env(instance=inst, n_traj=trainer.starts,
                           rollout_horizon_steps=trainer.horizon, objective_config=OBJ,info_level="light",**cfg["env"])
          for inst in instances]
    trainer.stage="encoding/decoding: rollout"
    gamma=t.training_gamma(cfg)
    if getattr(trainer, "time_ppo_phases", False):
        torch.cuda.synchronize(trainer.device)
        collect_start = time.perf_counter()
    batch=t.collect_rollout(trainer.policy,envs,rollout_steps=trainer.horizon,decode_mode="sample",device=trainer.device,
                            seed=seed,cache_static_embeddings=True,reward_discount_factor=gamma)
    if getattr(trainer, "time_ppo_phases", False):
        torch.cuda.synchronize(trainer.device)
        collect_seconds = time.perf_counter() - collect_start
    returns=t.compute_returns(batch.rewards,batch.dones,gamma=gamma)
    adv=returns-batch.values
    active=adv[batch.valid]
    if active.numel()>1:
        adv=(adv-active.mean())/(active.std(unbiased=False)+1e-8)
    trainer.stage="training-reward/replay"
    successes=0
    replayed=0
    cases=[]
    sums=(batch.rewards * batch.valid).sum(0).detach().cpu().numpy()
    for i,(task,inst,info,env) in enumerate(zip(tasks,instances,batch.final_infos,envs)):
        success=np.flatnonzero(info["success"])
        successes+=len(success)
        routes=env.unwrapped.get_routes()
        # All reconstructed rewards use the physical public road distance; all validation winners use full route replay.
        expected=-np.asarray(info["objective_distance_km"])/env.unwrapped.reward_objective_scale
        if len(success) and not np.allclose(sums[i,success],expected[success],rtol=1e-5,atol=1e-3):
            raise ValueError("TERRAN successful actor reward disagrees with its public objective")
        idx=int(success[0]) if len(success) else 0
        case=audit(task,inst,info,routes[idx],idx)
        if len(success) and not case["replay"]["valid"]:
            raise ValueError(f"Native successful TERRAN candidate failed public replay: {case['replay']}")
        replayed+=case["replay"]["valid"]
        if trainer.report_routes:
            verified=0
            for j in success:
                cmp=evaluate(task,routes[j])
                if abs(cmp["distance_m"]-info["objective_distance_km"][j]*1000)>1:
                    raise ValueError("candidate road cost mismatch")
                verified+=1
            case.update(all_success_replayed=verified,success_count=len(success))
            cases.append(case)
    rng=np.random.default_rng(seed+17)
    order=np.arange(len(envs),dtype=np.int64)
    limits=cfg["training"]
    total=int(batch.actions.size(0))
    chunk=limits["ppo_step_chunk_size"]
    grads,deltas,losses=[],[],[]
    component_sums = np.zeros(3, dtype=np.float64)
    update_size = trainer.ppo_update_instances
    if getattr(trainer, "time_ppo_phases", False):
        torch.cuda.synchronize(trainer.device)
        update_start = time.perf_counter()
    for _ in range(limits["ppo_update_epochs"]):
        rng.shuffle(order)
        if trainer.fixed_update_instances:
            groups = [order[i:i+update_size] for i in range(0, len(order), update_size)]
        else:
            # Legacy comparison/probe callers may supply only a few environments.
            groups = np.array_split(order, min(limits["num_minibatches"], len(order)))
        for ix in groups:
            trainer.optimizer.zero_grad(set_to_none=True)
            count=t._valid_transition_count(batch,ix,step_end=total)
            if count<=0:
                raise ValueError("empty TERRAN PPO update")
            loss_sum=0.
            for start in range(0,total,chunk):
                end=min(start+chunk,total)
                weight=t._valid_transition_count(batch,ix,start,end)/count
                if not weight: continue
                trainer.stage="PPO encoding/decoding"
                loss,policy_loss,value_loss,entropy=t.evaluate_policy_loss(trainer.policy,batch,returns,adv.detach(),cfg,trainer.device,
                                                env_indices=ix,step_start=start,step_end=end)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite TERRAN PPO loss")
                loss_sum+=float(loss.detach())*weight
                component_sums += np.array([float(policy_loss), float(value_loss), float(entropy)]) * weight
                trainer.stage="backward"
                (loss*weight).backward()
            grad,delta=trainer._optimizer_step()
            grads.append(grad); deltas.append(delta); losses.append(loss_sum)
    timings = {}
    if getattr(trainer, "time_ppo_phases", False):
        torch.cuda.synchronize(trainer.device)
        timings = dict(rollout_s=collect_seconds, ppo_s=time.perf_counter()-update_start)
    native_trunc=np.stack([env.unwrapped.truncated for env in envs]).astype(bool)
    horizon_trunc=batch.rollout_budget_exhausted.detach().cpu().numpy().astype(bool)
    # Each Adam objective is a transition-weighted mean. The native trainer
    # reports the arithmetic mean of these objectives across all PPO updates.
    components = dict(zip(("policy_loss", "value_loss", "entropy"), (component_sums / len(grads)).tolist()))
    return dict(**timings, loss_components=components, loss_weight=len(grads), reward=float(sums.mean(axis=1, dtype=np.float64).mean()),
                reward_weight=len(instances), rollout_steps=trainer.horizon, adam_update_instances=update_size,
                rollout_storage_device=str(batch.actions.device), optimizer_steps=len(grads),grad_norm=max(grads),grad_norm_min=min(grads),
                parameter_delta=max(deltas),min_parameter_delta=min(deltas),loss=float(np.mean(losses)),train_stage="ppo",
                truncated=int((native_trunc|horizon_trunc).sum()),native_truncated=int(native_trunc.sum()),
                rollout_budget_exhausted=int(horizon_trunc.sum()),truncation_overlap=int((native_trunc&horizon_trunc).sum()),
                trajectories=batch.trajectory_steps.numel(),
                trajectory_steps_max=int(batch.trajectory_steps.max()),actor_success=successes,replay_feasible=replayed,
                ppo_epochs=limits["ppo_update_epochs"],ppo_minibatches=len(groups),
                update_trajectory_reuses=limits["ppo_update_epochs"],
                **({"cases":cases} if trainer.report_routes else {}))
