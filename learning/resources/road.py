"""Cus100 GPU resource measurements with native RRNCO/RADAR models and EVRPTW-B replay."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adapters.paths import DEPS
from learning.road.run import inputs as accepted_inputs
from replay import InvalidRoute, evaluate
from runtime import file_hash, load_view, write_json

SOURCES = DEPS / "learning"


def checkpoint(model, view):
    env_name = "rcvrp" if view == "cvrp" else "rcvrptw"
    if model == "matnet-radar":
        return SOURCES / "RADAR/Matnet_radar/acvrp/result/radar_official_checkpoint/checkpoint-2100.pt"
    root = SOURCES / ("checkpoints/rrnco" if model == "rrnco" else "RADAR/RRNCO_radar/checkpoints/radar")
    return root / env_name / "epoch_199.ckpt"


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def memory():
    return dict(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def prepare(task, model, view):
    road = task.matrices["shortest_distance_m"]
    if model == "matnet-radar":
        capacity = json.loads(task.info["vehicle_json"])["cargo_capacity_cm3"]
        return {"distance_matrix": torch.tensor(road / max(1., road.max()), dtype=torch.float32)[None],
                "demand": torch.tensor(task.nodes["demand_cm3"].to_numpy()[1:] / capacity, dtype=torch.float32)[None]}
    fields = accepted_inputs(task)
    if view == "vrptw":
        # Keep the checkpoint's 4.6-unit shift and one unit for windows, service and travel.
        start, end = json.loads(task.info["vehicle_json"])["operating_window_s"]
        seconds_factor = 4.6 / (end - start)
        road_s = task.matrices["shortest_distance_time_s"]
        windows = np.column_stack([task.nodes[k].to_numpy() for k in ("ready_s","due_s")]).copy()
        windows[0] = (start,end)
        for key, arr in [("duration_matrix",road_s), ("service_time",task.nodes["service_s"].to_numpy()),
                         ("time_windows",windows-start)]:
            fields[key] = torch.tensor(arr * seconds_factor,dtype=torch.float32)[None]
    return fields


class RoadModel:
    def __init__(self, name, view, amp_scale, lr, fp32_train, stable=False, compare_logits=False, initialization="transfer"):
        self.fp32_train = fp32_train
        self.check_inputs = False
        self.name = name
        self.view = view
        self.mat = name == "matnet-radar"
        if initialization not in ("scratch", "transfer"):
            raise ValueError(f"unknown initialization {initialization}")
        ckpt = checkpoint(name, view) if initialization == "transfer" else None
        if self.mat:
            src = SOURCES / "RADAR/Matnet_radar"
            sys.path[:0] = [str(src / "acvrp"), str(src)]
            from ACVRPEnv import ACVRPEnv
            from ACVRPModel import ACVRPModel
            self.env_class = ACVRPEnv
            self.starts = 100
            self.policy = ACVRPModel(embedding_dim=256,sqrt_embedding_dim=16,encoder_layer_num=5,
                        qkv_dim=32,sqrt_qkv_dim=32**.5,head_num=8,logit_clipping=10,
                        ff_hidden_dim=512,ms_hidden_dim=16,ms_layer1_init=.5**.5,ms_layer2_init=.25,
                        eval_type="argmax",one_hot_seed_cnt=100)
            if ckpt is not None:
                self.policy.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["model_state_dict"],strict=True)
            self.policy.cuda()
            self.optimizer = torch.optim.Adam(self.policy.parameters(),lr=4e-4,weight_decay=1e-6)
        else:
            src = SOURCES / ("real-routing-nco" if name=="rrnco" else "RADAR/RRNCO_radar")
            sys.path.insert(0,str(src))
            from rrnco.utils import patch_torchrl_specs
            patch_torchrl_specs()
            from rrnco.models import RRNet
            from rrnco.models.utils.transforms import StateAugmentation
            from rrnco.envs.rcvrp import RCVRPEnv
            from rrnco.envs.rmtvrp import RMTVRPEnv
            self.augment = StateAugmentation(augment_fn="dihedral8",no_aug_coords=False)
            self.env = (RCVRPEnv if view=="cvrp" else RMTVRPEnv)(generator_params={"num_loc":100},check_solution=False)
            self.starts = 101 if view=="cvrp" else 100
            if ckpt is None:
                # Use the actual upstream experiment YAML, including the RADAR encoder selection.
                from omegaconf import OmegaConf
                experiment = "rrnet.yaml" if name == "rrnco" else "rradar_coords_mm.yaml"
                cfg = OmegaConf.to_container(OmegaConf.load(src / "configs/experiment" / experiment), resolve=False)["model"]
                policy_kwargs = dict(cfg["policy"])
                policy_kwargs.pop("_target_")
                policy_kwargs.pop("env_name")  # RRNet supplies the name of the real problem-view environment.
                self.learner = RRNet(self.env, policy_kwargs=policy_kwargs, baseline="shared",
                                     no_aug_coords=cfg["no_aug_coords"], batch_size=cfg["batch_size"],
                                     optimizer_kwargs=cfg["optimizer_kwargs"])
                self.policy = self.learner.policy
            else:
                self.learner = RRNet.load_from_checkpoint(str(ckpt),map_location="cpu",
                                                strict=False,load_baseline=False,weights_only=False)
                self.policy = self.learner.policy
                state = torch.load(ckpt,map_location="cpu",weights_only=False)["state_dict"]
                self.policy.load_state_dict({k.removeprefix("policy."):v for k,v in state.items() if k.startswith("policy.")},strict=True)
            self.policy.cuda()
            self.decoder_source = src/"rrnco/models/decoder.py"
            if stable:
                self.enable_stable_decoder(compare_logits)
            optim = self.learner.configure_optimizers()
            self.optimizer = optim[0][0] if isinstance(optim,tuple) else optim
        if lr:
            for group in self.optimizer.param_groups:
                group["lr"] = lr
        self.scaler = torch.amp.GradScaler("cuda",enabled=not self.mat and not fp32_train,init_scale=amp_scale)

    def enable_stable_decoder(self, compare_logits=False):
        from types import MethodType
        from road_stable import stable_forward
        if file_hash(self.decoder_source)!="78dcae722a2620296a60afb0cd36e067bf3f8707c0e870ec855a6d4e2e17ae06":
            raise ValueError("logaddexp requires the pinned author decoder")
        dec=self.policy.decoder
        dec.audit_stability=compare_logits
        dec.stability_stats=dict(values=0,native_nonfinite=0,stable_nonfinite=0,
                                 largest_actual_logit_minus_bias=-1e10,max_abs_vs_fp64=0.,max_abs_vs_finite_native=0.)
        dec.forward=MethodType(stable_forward,dec)

    def rollout(self, tasks, train):
        fields = [prepare(t,self.name,self.view) for t in tasks]
        batch = {k:torch.cat([f[k] for f in fields],dim=0) for k in fields[0]}
        self.policy.train(train)
        if self.mat:
            with torch.device("cuda"):
                env = self.env_class(node_cnt=100,pomo_size=self.starts)
                env.load_problems_manual(batch["distance_matrix"].cuda(),batch["demand"].cuda())
                reset_state = env.reset()[0]
                if self.check_inputs:
                    self.input_checks = audit_gpu_inputs(tasks,self.name,self.view,dict(distance_matrix=env.problems,demand=env.depot_node_demand[:,1:]))
                self.policy.pre_forward(reset_state)
                state,_,done = env.pre_step()
                probabilities = []
                while not done:
                    action,prob = self.policy(state)
                    if train:
                        probabilities.append(prob)
                    state,reward,done = env.step(action)
                actions = env.selected_node_list
                loss = None
                if train:
                    adv = reward - reward.mean(dim=1,keepdim=True)
                    loss = -(adv * torch.stack(probabilities,-1).log().sum(-1)).mean()
            units = torch.tensor([t.matrices["shortest_distance_m"].max() for t in tasks],device="cuda")
            return actions.detach(), (-reward * units[:,None]).detach(), loss
        from tensordict import TensorDict
        from rl4co.utils.ops import unbatchify
        n = len(tasks)
        td = TensorDict(batch,batch_size=[n])
        aug = 1 if train else 8
        state = self.env.reset(td)
        if not train:
            state = self.augment(state)
        state = state.cuda()
        if self.check_inputs:
            self.input_checks = audit_gpu_inputs(tasks,self.name,self.view,state)
        with torch.autocast("cuda",dtype=torch.float16,enabled=not (train and self.fp32_train)):
            out = self.policy(state,self.env,return_actions=True,phase="train" if train else "val",
                              calc_reward=True,num_starts=self.starts)
        if train:
            self.learner.calculate_loss(state,td,out,unbatchify(out["normalized_reward"],self.starts),
                                        unbatchify(out["log_likelihood"],self.starts))
            self.last_loss_components = {k: float(out[k].detach() if torch.is_tensor(out[k]) else out[k])
                                         for k in ("reinforce_loss", "bl_loss")}
        actions = unbatchify(out["actions"],(aug,self.starts)).reshape(n,-1,out["actions"].shape[-1])
        metres = -unbatchify(out["reward"],(aug,self.starts)).reshape(n,-1)
        return actions.detach(),metres.detach(),out.get("loss")


def audit_gpu_inputs(tasks,model,view,state):
    """Compare CUDA state entering the actual policy with release rows in physical customer order."""
    results = []
    for i,task in enumerate(tasks):
        nodes = task.nodes
        vehicle = json.loads(task.info["vehicle_json"])
        distances = task.matrices["shortest_distance_m"]
        demand = nodes["demand_cm3"].to_numpy() / vehicle["cargo_capacity_cm3"]
        source_ids = nodes["node_idx"].to_numpy()
        np.testing.assert_array_equal(source_ids,np.arange(101))
        expected = {"distance_matrix":distances / distances.max()}
        if view=="cvrp":
            expected["demand"]=demand[1:]
        else:
            start,end=vehicle["operating_window_s"]
            windows=np.column_stack([nodes[k].to_numpy() for k in ("ready_s","due_s")]).copy()
            windows[0]=[start,end]
            factor=4.6/(end-start)
            expected.update(demand_linehaul=demand,duration_matrix=task.matrices["shortest_distance_time_s"]*factor,
                            service_time=nodes["service_s"].to_numpy()*factor,time_windows=(windows-start)*factor)
        if model!="matnet-radar":
            coordinates=np.column_stack([nodes[k].to_numpy() for k in ("lat","lon")])
            span=np.ptp(coordinates,axis=0)
            expected["locs"]=(coordinates-coordinates.min(axis=0))/np.where(span>0,span,1)
        errors={}
        for key,wanted in expected.items():
            field=state[key]
            if field.device.type!="cuda":
                raise ValueError(f"{key} is on {field.device}")
            # The first as-read coordinates are the identity member. Every symmetry must preserve arcs and customer order.
            members=field[i::len(tasks)] if key!="locs" else field[i:i+1]
            members=members.detach().cpu().double().numpy()
            reference=np.broadcast_to(wanted,members.shape)
            np.testing.assert_allclose(members,reference,rtol=2e-6,atol=2e-7)
            errors[key]=dict(max_abs=float(np.abs(members-reference).max()),copies=len(members))
        matrices={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in task.matrices.items()
                  if k in ("shortest_distance_m","shortest_distance_time_s")}
        results.append(dict(instance_id=task.info["instance_id"],customers=int(len(source_ids)-1),
                            source_matrices=matrices,cuda_field_checks=errors))
    return results


def routes_of(seq):
    routes, leg = [], [0]
    for k in seq:
        if k:
            leg.append(k)
        elif len(leg)>1:
            routes.append(leg+[0])
            leg=[0]
    if len(leg)>1:
        routes.append(leg+[0])
    return routes


def audit(tasks,entries,actions,metres,all_replays):
    actions = actions.cpu().numpy()
    metres = metres.cpu().double().numpy()
    result = []
    for entry,t,seq,cost in zip(entries,tasks,actions,metres):
        matrix=t.matrices["shortest_distance_m"]
        pad = np.pad(seq,((0,0),(1,1)))
        raw = matrix[pad[:,:-1],pad[:,1:]].sum(axis=1)
        error = np.abs(raw-cost)
        if not np.allclose(raw,cost,rtol=3e-6,atol=.05):
            raise ValueError(f"candidate reward/road mismatch for {entry['instance_id']}: {error.max()}")
        native_idx = int(np.argmin(cost))
        indices = range(len(seq)) if all_replays else [native_idx]
        feasible=0
        selected=None
        first_failure=None
        native_valid=False
        for idx in indices:
            routes = routes_of(seq[idx].tolist())
            try:
                rep=evaluate(t,routes)
            except InvalidRoute as ex:
                first_failure=first_failure or str(ex)
                continue
            if idx==native_idx:
                native_valid=True
            if not math.isclose(rep['distance_m'],raw[idx],rel_tol=1e-10):
                raise ValueError("replay distance differs from source arc sum")
            feasible+=1
            if selected is None or rep["distance_m"]<selected["distance_m"]:
                selected=dict(routes=routes,**rep)
        result.append(dict(instance_id=entry["instance_id"],city=entry["city"],sha256=entry["sha256"],
                 source_matrix_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),
                 customer_count=t.info["customer_count"],candidate_count=len(seq),replayed=len(indices),
                 feasible_candidates=feasible,native_winner_feasible=native_valid,
                 max_reward_error_m=float(error.max()),native_winner_m=float(raw[native_idx]),
                 selected=selected,first_failure=first_failure))
    return result


class GradientOverflow(FloatingPointError):
    def __init__(self, evidence):
        super().__init__("nonfinite road-policy gradients before optimizer.step")
        self.evidence = evidence


def action_digest(logs):
    h = hashlib.sha256()
    for _, _, actions, _ in logs:
        h.update(np.asarray(actions.shape, dtype="<i8").tobytes())
        h.update(actions.contiguous().numpy().tobytes())
    return h.hexdigest()


def verified_adam_step(runner, grad_norm):
    params=[p for group in runner.optimizer.param_groups for p in group["params"] if p.grad is not None]
    if not params:
        raise FloatingPointError("no trainable parameter received an autograd gradient")
    before=[p.detach().clone() for p in params]
    norm=float(grad_norm)
    if norm==0:
        # Distinguish an exactly zero objective gradient from a float32 norm underflow.
        norm=float(torch.stack([torch.linalg.vector_norm(p.grad.double()) for p in params]).norm())
    steps_before = ([int(runner.optimizer.state[p].get("step",0)) for p in params] if norm==0 else [])
    runner.scaler.step(runner.optimizer)
    runner.scaler.update()
    differences=torch.stack([(p.detach()-old).abs().amax() for p,old in zip(params,before)])
    maximum=float(differences.amax())
    if not math.isfinite(maximum) or maximum==0:
        raise FloatingPointError("Adam did not produce a finite change to the policy")
    stats=dict(grad_norm=norm,sample_parameter_delta=maximum)
    if norm==0:
        advanced=all(int(runner.optimizer.state[p]["step"])==s+1 for p,s in zip(params,steps_before))
        if not advanced:
            raise FloatingPointError("Adam counters failed to advance on the finite zero-gradient batch")
        stats["finite_zero_gradient_update"]=dict(checked_tensors=len(params),
            changed_tensors=int(differences.count_nonzero()),max_parameter_change=maximum,
            adam_counters_advanced=True)
    return stats


def one_update(runner, entries, microbatch, acc, train, all_replays, *, record_actions=False):
    logs=[]
    losses=[]
    components=[]
    torch.cuda.reset_peak_memory_stats()
    started=clock()
    data_seconds=0.
    rollout_seconds=0.
    if train:
        runner.optimizer.zero_grad(set_to_none=True)
    for a in range(acc):
        group=entries[a*microbatch:(a+1)*microbatch]
        t0=clock()
        tasks=[load_view(Path(r["path"]),runner.view) for r in group]
        if [t.info["instance_id"] for t in tasks] != [r["instance_id"] for r in group]:
            raise ValueError("release instance id does not match manifest")
        data_seconds+=clock()-t0
        t0=clock()
        with torch.set_grad_enabled(train):
            actions,metres,loss=runner.rollout(tasks,train)
        rollout_seconds+=clock()-t0
        if train:
            runner.scaler.scale(loss/acc).backward()
            losses.append(float(loss.detach()))
            components.append(dict(reinforce_loss=losses[-1]) if runner.mat else runner.last_loss_components)
        logs.append((tasks,group,actions.cpu(),metres.cpu()))
    stats={}
    if train:
        runner.scaler.unscale_(runner.optimizer)
        try:
            grad=torch.nn.utils.clip_grad_norm_(runner.policy.parameters(),float("inf") if runner.mat else 1.,
                                                error_if_nonfinite=True)
        except RuntimeError as exc:
            if "non-finite" not in str(exc):
                raise
            bad=[name for name,p in runner.policy.named_parameters()
                 if p.grad is not None and not torch.isfinite(p.grad).all()]
            raise GradientOverflow(dict(nonfinite_gradient_tensors=bad,actions_sha256=action_digest(logs),
                                        source_instances=len(entries),trajectories=len(entries)*runner.starts)) from exc
        stats.update(verified_adam_step(runner,grad), loss=math.fsum(losses)/acc,
                     loss_components={k: math.fsum(d[k] for d in components)/acc for k in components[0]},
                     reward=-sum(float(metres.double().mean(-1).sum()) for _,_,_,metres in logs)/len(entries))
        if "finite_zero_gradient_update" in stats:
            ranges=torch.cat([cost.amax(-1)-cost.amin(-1) for _,_,_,cost in logs])
            stats["finite_zero_gradient_update"].update(instances=len(entries),equal_road_reward_instances=int((ranges==0).sum()),
                                                       max_within_instance_road_range_m=float(ranges.max()))
        if record_actions or "finite_zero_gradient_update" in stats:
            stats["actions_sha256"]=action_digest(logs)
    end=clock()
    peaks=memory()
    details=[]
    for tasks,group,actions,metres in logs:
        details.extend(audit(tasks,group,actions,metres,all_replays))
    return dict(batch=microbatch,accumulation=acc,instances=len(entries),seconds=end-started,
                rollout_seconds=rollout_seconds,read_seconds=data_seconds,replay_seconds=time.perf_counter()-end,
                **peaks,**stats,instances_detail=details)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["rrnco","rrnco-radar","matnet-radar"],required=True)
    p.add_argument("--view",choices=["cvrp","vrptw"],required=True)
    p.add_argument("--manifest",type=Path,default=ROOT/"outputs/cus100-2080ti/manifest.json")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batches",type=int,nargs="+",default=[1,2,4])
    p.add_argument("--accumulation",type=int,default=1)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--val-batch",type=int,default=2)
    p.add_argument("--mode",choices=["all","train","val","audit","native"],default="all")
    p.add_argument("--stable-log",action="store_true",help="Test a separately labeled equivalent log-space decoder expression; for training only.")
    p.add_argument("--compare-logits",action="store_true",help="Record paired native and stabilized values on the same real rollout. Exclude diagnostic timings.")
    p.add_argument("--native-trainer",action="store_true",help="Time original MatNet ACVRPTrainer._train_one_batch including native backward.")
    p.add_argument("--diagnose",action="store_true",help="Trace a failing backward operator. Diagnostic timings are excluded.")
    p.add_argument("--lr",type=float)
    p.add_argument("--fp32-train",action="store_true",help="Use full precision for training on this GPU and retain native evaluation precision.")
    p.add_argument("--amp-scale",type=float,default=.5)
    args=p.parse_args()
    if args.model=="matnet-radar" and args.view!="cvrp":
        p.error("MatNet ACVRP requires CVRP")
    if torch.cuda.device_count()!=1 or "2080 Ti" not in torch.cuda.get_device_name():
        raise ValueError("requires a single visible RTX 2080 Ti")
    torch.autograd.set_detect_anomaly(args.diagnose)
    if args.stable_log and args.mode!="train":
        p.error("stable-log only applies to training probes")
    seed=1234
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("medium")
    cases=json.loads(args.manifest.read_text())
    weight=checkpoint(args.model,args.view)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    versions={p:importlib.metadata.version(p) for p in ("torch","torchrl","tensordict","rl4co","numpy","pyarrow")}
    report=dict(augmentation_order="native reset then dihedral8",model=args.model,view=args.view,device=torch.cuda.get_device_name(),versions=versions,
                cuda=torch.version.cuda,seed=seed,checkpoint=str(weight),checkpoint_sha256=file_hash(weight),
                manifest_sha256=file_hash(args.manifest),command=sys.argv,validation=[],training=[])
    def reset():
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        gc.collect()
        torch.cuda.empty_cache()
        t0=clock()
        r=RoadModel(args.model,args.view,args.amp_scale,args.lr,args.fp32_train,args.stable_log,args.compare_logits)
        return r,clock()-t0
    if args.mode=="native":
        if args.model!="matnet-radar":
            p.error("native trainer cross-check is specific to MatNet")
        entries=cases["train"][:2]
        tasks=[load_view(Path(r["path"]),args.view) for r in entries]
        runner,report["load_s"]=reset()
        from ACVRPTrainer import ACVRPTrainer
        trainer=ACVRPTrainer.__new__(ACVRPTrainer)
        trainer.model=runner.policy
        trainer.optimizer=runner.optimizer
        rng_seed=1047
        def seed_rollout():
            torch.manual_seed(rng_seed)
            torch.cuda.manual_seed_all(rng_seed)
        with torch.device("cuda"):
            env=runner.env_class(node_cnt=100,pomo_size=100)
            fields=[prepare(t,args.model,args.view) for t in tasks]
            batch={k:torch.cat([x[k] for x in fields]).cuda() for k in fields[0]}
            def load_release(batch_size):
                assert batch_size==len(entries)
                env.load_problems_manual(batch["distance_matrix"],batch["demand"])
            env.load_problems=load_release
            trainer.env=env
            seed_rollout()
            original_score,original_loss=trainer._train_one_batch(len(entries))
        native_actions=env.selected_node_list.cpu()
        native_parameters={k:v.detach().cpu().clone() for k,v in trainer.model.named_parameters()}
        native_grads={k:v.grad.detach().cpu().clone() for k,v in trainer.model.named_parameters() if v.grad is not None}
        native_gradient_norm=float(torch.nn.utils.clip_grad_norm_(runner.policy.parameters(),float("inf"),error_if_nonfinite=True))
        del trainer,runner
        runner,_=reset()
        seed_rollout()
        actions,metres,loss=runner.rollout(tasks,True)
        loss.backward()
        runner.optimizer.step()
        maxdiff=max(float((v.detach().cpu()-native_parameters[k]).abs().max()) for k,v in runner.policy.named_parameters())
        assert torch.equal(native_actions,actions.cpu())
        assert abs(float(loss.detach())-original_loss)<1e-5
        diffs={k:(v.detach().cpu()-native_parameters[k]).abs() for k,v in runner.policy.named_parameters()}
        grad_diff={k:float((v.grad.detach().cpu()-native_grads[k]).abs().max()) for k,v in runner.policy.named_parameters() if v.grad is not None}
        diff_count=sum(int((v>2e-6).sum()) for v in diffs.values())
        param_count=sum(v.numel() for v in diffs.values())
        rms=(sum(float(v.double().square().sum()) for v in diffs.values())/param_count)**.5
        scale=np.array([t.matrices["shortest_distance_m"].max() for t in tasks])
        unit_score=float((metres.cpu().double().numpy().min(1)/scale).mean())
        assert abs(original_score-unit_score)<1e-5
        report.update(native_trainer="ACVRPTrainer._train_one_batch",train_input_seed=rng_seed,
                      native_loss=original_loss,adapter_loss=float(loss.detach()),native_normalized_score=original_score,
                      replay_normalized_best_score=unit_score,identical_actions=bool(torch.equal(actions.cpu(),native_actions)),
                      native_gradient_norm=native_gradient_norm,all_parameter_update_max_abs_difference=maxdiff,
                      parameters_gt_2e_6=diff_count,total_parameters=param_count,parameter_update_rms_difference=rms,
                      maximum_gradient_abs_difference=max(grad_diff.values()),worst_gradient_parameters=sorted(grad_diff.items(),key=lambda kv:-kv[1])[:5],
                      worst_poststep_parameters=sorted([(k,float(v.max())) for k,v in diffs.items()],key=lambda kv:-kv[1])[:5],
                      instances_detail=audit(tasks,entries,actions,metres,True))
        write_json(args.out,report)
        return
    if args.mode=="audit":
        runner,report["load_s"]=reset()
        runner.check_inputs=True
        report["batched_train_input_rollout"]=one_update(runner,cases["train"][:2],2,1,False,True)
        report["gpu_input_fields"]=runner.input_checks
        write_json(args.out,report)
        return
    if args.mode!="train":
        runner,report["load_s"]=reset()
        report["validation_warmup"]=one_update(runner,cases["train"][:args.val_batch],args.val_batch,1,False,True)
        group=cases["val"]
        for i in range(0,len(group),args.val_batch):
            selected=group[i:i+args.val_batch]
            report["validation"].append(one_update(runner,selected,len(selected),1,False,True))
            write_json(args.out,report)
        del runner
    if args.mode!="val":
        update=one_update
        if args.native_trainer:
            if args.model!="matnet-radar" or args.mode!="train":
                p.error("original trainer timing requires matnet-radar and --mode train")
            from road_matnet import original_update
            update=original_update
        for bs in args.batches:
            row=dict(microbatch=bs,accumulation=args.accumulation,effective_batch=bs*args.accumulation,
                     timed=[],status="running")
            report["training"].append(row)
            try:
                runner,row["load_s"]=reset()
                row["optimizer"]=type(runner.optimizer).__name__
                row["lr"]=runner.optimizer.param_groups[0]["lr"]
                row["starts"]=runner.starts
                effective=row["effective_batch"]
                for step in range(args.repeats+1):
                    pool=cases["train"]
                    group=[pool[i % len(pool)] for i in range(step*effective,(step+1)*effective)]
                    if len(group)!=effective or len(set(r['instance_id'] for r in group))!=effective:
                        raise ValueError("inadequate distinct train inputs")
                    result=update(runner,group,bs,args.accumulation,True,step==0 and bs==2)
                    if step==0:
                        row["warmup"]=result
                    else:
                        row["timed"].append(result)
                    write_json(args.out,report)
                row["status"]="ok"
                if args.compare_logits:
                    row["logit_accuracy"]=runner.policy.decoder.stability_stats
            except (RuntimeError,ValueError,StopIteration) as error:
                row["status"]="failed"
                row["error"]=f"{type(error).__name__}: {error}"
                row["failed_step_peak"]=memory()
            finally:
                if "runner" in locals():
                    del runner
            write_json(args.out,report)
    write_json(args.out,report)
    print(args.model,args.view,"val",len(report["validation"]),
          [(r["microbatch"],r["status"],r.get("error","")[:80]) for r in report["training"]],flush=True)


if __name__=="__main__":
    main()
