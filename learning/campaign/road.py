"""Road-policy training and independent validation on public EVRPTW-D instances."""
from math import floor, gcd
from pathlib import Path
import os
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = ROOT / "learning/resources"
sys.path.insert(0, str(RESOURCES))
sys.path.insert(0, str(ROOT))

from learning.resources import road as measured
from learning.resources.road_matnet import original_update
from learning.campaign.road_recovery import train_batch


def reproducible_cuda():
    # The author losses gather nodes repeatedly; the default CUDA backward uses
    # unordered atomic reductions even when the sampled tours and RNG match.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False


class Adapter:
    def __init__(self, model, view, size=100, starts=None, batch=None, amp_scale=.5, fp32_train=False,
                 fp32_from_step=None, initialization="transfer", train_epochs=30):
        self.model, self.view, self.size = model, view, size
        self.microbatch = batch or (16 if model == "rrnco" else 32)
        self.initialization = initialization
        self.runner = measured.RoadModel(model, view, amp_scale, None, fp32_train, stable=model=="rrnco-radar",
                                         initialization=initialization)
        self.starts = starts or (size + int(model!="matnet-radar" and view=="cvrp"))
        self.runner.starts = self.starts
        self.stage = "initialization"
        if self.runner.mat:
            native_env = self.runner.env_class
            def sized_env(**kwargs):
                return native_env(**{**kwargs, "node_cnt":size, "pomo_size":self.starts})
            self.runner.env_class = sized_env
            self.runner.policy.model_params["one_hot_seed_cnt"] = size
            milestones = [floor(30*2001/2100+.5),floor(30*2101/2100+.5)]
        else:
            self.runner.env = type(self.runner.env)(generator_params={"num_loc":size},check_solution=False)
            milestones = [floor(30*180/200+.5),floor(30*195/200+.5)]
        if initialization == "scratch":
            milestones = [2001,2101] if self.runner.mat else [180,195]
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.runner.optimizer,milestones=milestones,gamma=.1)
        self.milestones = milestones
        weight=measured.checkpoint(model,view) if initialization == "transfer" else None
        self.config=dict(model=model,view=view,customers=size,author_checkpoint=str(weight) if weight else None,
                         weight_sha256=measured.file_hash(weight) if weight else None,
                         initialization=initialization,optimizer="Adam",
                         reward_definition=("negative native directed-road distance / instance maximum arc (dimensionless); no penalty"
                                            if self.runner.mat else "negative directed-road distance (metres); no penalty"),
                         lr=self.runner.optimizer.param_groups[0]["lr"],weight_decay=1e-6,
                         starts=self.starts,validation_augmentations=1 if self.runner.mat else 8,
                         validation_decode="greedy",train_decode="sampling",microbatch=self.microbatch,
                         full_epoch_count=train_epochs,lr_schedule=("MultiStepLR, gamma=.1; absolute author epochs"
                         if initialization=="scratch" else "MultiStepLR end of epoch, gamma=.1; nearest source milestone at 30 epochs"),
                         milestones=milestones,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                         cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),amp_scale_initial=None if self.runner.mat else amp_scale,
                         precision="float32" if self.runner.mat or fp32_train else "float16 mixed",
                         training_decoder="logaddexp" if model=="rrnco-radar" else "author",
                         validation_decoder="author",
                         author_source=("RADAR/Matnet_radar/acvrp/train.py" if self.runner.mat else
                         ("real-routing-nco/configs/experiment/rrnet.yaml" if model=="rrnco" else
                          "RADAR/RRNCO_radar/configs/experiment/rradar_coords_mm.yaml")))
        self.decoder = self.runner.policy.decoder
        self.training_forward = self.decoder.forward
        self.evaluation_forward = type(self.decoder).forward.__get__(self.decoder,type(self.decoder))
        self.stable_training = model=="rrnco-radar"
        self.fp32_from_step = fp32_from_step
        if fp32_from_step is not None:
            self.config["float32_from_global_step"] = fp32_from_step
            self.config["float32_reason"] = "recurrent FP16 overflows; original zero-based update 896 on Cus100 RRNCO CVRP"
        if not self.runner.mat:
            self.config["nonfinite_recovery"] = "restore whole effective batch and RNG; lower AMP loss scale to .03125; pinned logaddexp training decoder if needed; FP32 for this batch if needed"
        self.runner.policy.encoder.register_forward_pre_hook(lambda *_: self._set_stage("encoding"))
        self.decoder.register_forward_pre_hook(lambda *_: self._set_stage("decoding"))
        # The first gradient on a trainable decoder parameter marks real backward work.
        for p in self.decoder.parameters():
            if p.requires_grad:
                p.register_hook(self._grad_stage)

    def _set_stage(self, name):
        self.stage = name

    def _grad_stage(self, grad):
        self.stage = "backward"
        return grad

    def enable_stable_training(self, compare_logits=False):
        self.runner.enable_stable_decoder(compare_logits)
        self.training_forward = self.decoder.forward
        self.stable_training = True

    def enable_fp32_training(self):
        self.runner.fp32_train = True
        self.runner.scaler = torch.amp.GradScaler("cuda",enabled=False)

    def update(self, rows, epoch, step):
        if not rows:
            raise ValueError("empty effective batch")
        if self.fp32_from_step is not None and step>=self.fp32_from_step and not self.runner.fp32_train:
            self.enable_fp32_training()
        self.stage = "input"
        self.decoder.forward = self.training_forward
        # Typical tail is 16. For arbitrary smaller tails, use equally sized
        # subbatches so that native loss.mean() is weighted by raw examples.
        micro = min(self.microbatch, len(rows))
        if len(rows)%micro:
            micro=gcd(len(rows),micro)
        acc = len(rows)//micro
        if self.runner.mat:
            rec=original_update(self.runner,rows,micro,acc,True,False)
        else:
            rec=train_batch(self,rows,micro,acc,record_actions=step==self.fp32_from_step)
        if not np.isfinite(rec["grad_norm"]) or rec["sample_parameter_delta"]<=0:
            raise ValueError("optimizer update failed its gradient/parameter checks")
        details=rec["instances_detail"]
        return dict(**{k:rec[k] for k in ("precision_retries","actions_sha256","decoder_diagnostic","finite_zero_gradient_update",
                    "training_precision","loss_scale","training_decoder") if k in rec},
                    instance_ids=[r["instance_id"] for r in details],optimizer_steps=1,
                    grad_norm=rec["grad_norm"],parameter_delta=rec["sample_parameter_delta"],
                    truncated=0,trajectories=len(rows)*self.starts,starts=self.starts,
                    microbatch=micro,accumulation=acc,effective_batch=len(rows),
                    stage="train", loss_weight=len(rows), reward=rec["reward"], loss_components=rec["loss_components"],
                    training_augmentations=1,loss=rec["loss"],update_seconds=rec["seconds"]+rec["replay_seconds"],
                    feasible=sum(r["native_winner_feasible"] for r in details),
                    max_reward_error_m=max(r["max_reward_error_m"] for r in details),
                    mean_native_winner_m=float(np.mean([r["native_winner_m"] for r in details])),
                    learning_rate=self.runner.optimizer.param_groups[0]["lr"],
                    peak_allocated_mib=rec["peak_allocated_mib"],peak_reserved_mib=rec["peak_reserved_mib"])

    def validate(self,row,seed):
        self.stage = "input"
        self.decoder.forward = self.evaluation_forward
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            rec=measured.one_update(self.runner,[row],1,1,False,True)
        d=rec["instances_detail"][0]
        best=d["selected"]
        return dict(instance_id=d["instance_id"],feasible=best is not None,
                    distance_m=best["distance_m"] if best else None,
                    routes=best["routes"] if best else [],reason=None if best else d["first_failure"],
                    candidates=d["candidate_count"],feasible_candidates=d["feasible_candidates"],
                    native_winner_feasible=d["native_winner_feasible"],native_winner_m=d["native_winner_m"],
                    first_invalid_candidate_reason=d["first_failure"],
                    starts=self.starts,augmentations=1 if self.runner.mat else 8,raw_reward_max_error_m=d["max_reward_error_m"],
                    sha256=d["sha256"],source_matrix_sha256=d["source_matrix_sha256"],
                    peak_allocated_mib=rec["peak_allocated_mib"],peak_reserved_mib=rec["peak_reserved_mib"],
                    decode_s=rec["rollout_seconds"],replay_s=rec["replay_seconds"],read_s=rec["read_seconds"])

    def state_dict(self):
        return dict(policy=self.runner.policy.state_dict(),optimizer=self.runner.optimizer.state_dict(),
                    scheduler=self.scheduler.state_dict(),scaler=self.runner.scaler.state_dict(),
                    model=self.model,view=self.view,size=self.size,starts=self.starts,initialization=self.initialization,
                    microbatch=self.microbatch,milestones=self.milestones,stable_training=self.stable_training,
                    fp32_training=self.runner.fp32_train)

    def load_state_dict(self,state):
        if state.get("initialization","transfer") != self.initialization:
            raise ValueError("checkpoint initialization differs")
        expected=(self.model,self.view,self.size,self.starts,self.microbatch,self.milestones)
        actual=tuple(state[k] for k in ("model","view","size","starts","microbatch","milestones"))
        if actual!=expected:
            raise ValueError("Road checkpoint configuration changed")
        self.runner.policy.load_state_dict(state["policy"],strict=True)
        self.runner.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if state.get("fp32_training",False) and not self.runner.fp32_train:
            self.enable_fp32_training()
        self.runner.scaler.load_state_dict(state["scaler"])
        if state.get("stable_training") and not self.stable_training:
            self.enable_stable_training()

    def end_epoch(self,epoch):
        self.scheduler.step()
        return dict(completed_epoch=epoch,lr_next_epoch=self.runner.optimizer.param_groups[0]["lr"],
                    scheduler_milestones=self.milestones)

def build(job,seed,train_rows,*,initialization="transfer", train_epochs=None):
    model,view=job.rsplit("-",1)
    reproducible_cuda()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("medium")
    budget = train_epochs if train_epochs is not None else (1000 if initialization=="scratch" else 30)
    return Adapter(model,view,fp32_from_step=896 if job=="rrnco-cvrp" else None,
                   initialization=initialization,train_epochs=budget)
