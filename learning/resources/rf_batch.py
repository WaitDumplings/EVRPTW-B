"""RF-TE batched directed-road environment and native policy-gradient path."""
from contextlib import ExitStack, contextmanager
import json
import math
import pickle
import types

import numpy as np
import torch

from learning.pomo_cvrp_smoke import scaled_coordinates
from learning.rf.run import CheckpointUnpickler
from learning.campaign.rf_recovery import record_forward, check_unscaled_gradients


@contextmanager
def _limit_saved_activations(runner):
    """Move large saved activations to RAM only on exceptionally long multistart decodes."""
    if not getattr(runner, "spill_limit", None):
        yield
        return

    def pack(t):
        if not t.is_cuda or t.numel() < 65536:
            return t.detach()
        # Save only the underlying span of a view. A broadcast attention mask
        # has zero strides and expanding it would waste memory and change layout.
        span = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
        if span < 65536:
            return t.detach()
        flat = t.detach().as_strided((span,), (1,))
        runner.spilled_bytes += span * t.element_size()
        if getattr(runner, "recompute", None):
            host = torch.empty_like(flat, device="cpu", pin_memory=True)
            host.copy_(flat, non_blocking=True)
        else:
            host = flat.cpu()
        return (t.device, host, t.shape, t.stride())

    def unpack(saved):
        if isinstance(saved, tuple):
            device, tensor, shape, strides = saved
            return tensor.to(device, non_blocking=tensor.is_pinned()).as_strided(shape, strides)
        return saved

    with ExitStack() as stack:
        def check_budget(module, inputs):
            if torch.cuda.memory_allocated() >= runner.spill_limit:
                hook.remove()
                stack.enter_context(torch.autograd.graph.saved_tensors_hooks(pack, unpack))

        hook = runner.policy.decoder.register_forward_pre_hook(check_budget)
        stack.callback(hook.remove)
        yield


class RfRunner:
    model_name = "rf"

    def __init__(self, deps, view, device, *, customers=100, starts=None, initialization="transfer"):
        self.starts = customers if starts is None else starts
        if not 2 <= self.starts <= customers:
            raise ValueError("RF requires 2..customer_count distinct starts")
        from routefinder.envs import MTVRPEnv
        from routefinder.models import RouteFinderBase, RouteFinderPolicy
        from routefinder.utils import evaluate

        self.source = "routefinder/configs/experiment/main/rf/rf-transformer-100.yaml"
        self.checkpoint = deps / "checkpoints/routefinder/100/rf-transformer.ckpt"
        self.device = device
        self.timed = view == "vrptw"
        self.evaluate = evaluate
        timed = self.timed

        class RoadEnv(MTVRPEnv):
            def get_action_mask(self, td):
                idx = td.get("road_row", None)
                if idx is None:
                    idx = torch.arange(len(td), device=td["visited"].device)
                cap = self.capacities[idx, None]
                mask = ~td["visited"] & (td.get("used_cm3", 0.) + self.demands[idx] <= cap + 1e-6)
                if timed:
                    start = self.shift[idx, 0, None]
                    current = td.get("clock_s", start)
                    arrival = current + self.travel[idx, td["current_node"]]
                    begin = torch.maximum(arrival, self.ready[idx])
                    mask &= (begin <= self.due[idx] + 1e-8)
                    mask &= begin + self.service[idx] + self.travel[idx, :, 0] <= self.shift[idx, 1, None] + 1e-8
                at_depot = td["current_node"] == 0
                if (at_depot & ~mask[:, 1:].any(-1) & ~td["visited"][:, 1:].all(-1)).any():
                    raise ValueError("unserved customer cannot be served from depot")
                mask[:, 0] = ~at_depot | ~mask[:, 1:].any(-1)
                return mask

            def _reset(self, td, batch_size=None):
                state = super()._reset(td, batch_size)
                state["road_row"] = torch.arange(len(state), device=td.device)
                return state

            def _step(self, td):
                idx, prev, dest = td["road_row"], td["current_node"], td["action"]
                served = dest[:,None] != 0
                cap = self.capacities[idx,None]
                td["used_cm3"] = (td.get("used_cm3", 0.) + self.demands[idx, dest, None]) * served
                td["used_capacity_linehaul"] = (td["used_cm3"] / cap).float()
                length = td["current_route_length"] + self.roads[idx,prev,dest,None] / self.scales[idx,None]
                td["current_route_length"] = (length * served).float()
                if timed:
                    start, end = self.shift[idx,0,None], self.shift[idx,1,None]
                    arrival = td.get("clock_s", start) + self.travel[idx,prev,dest,None]
                    departure = torch.maximum(arrival, self.ready[idx,dest,None]) + self.service[idx,dest,None]
                    td["clock_s"] = torch.where(served, departure, start)
                    td["current_time"] = ((td["clock_s"] - start) * 4.6 / (end-start)).float()
                else:
                    td["current_time"] = td["current_route_length"]
                td["current_node"] = dest
                if getattr(self, "visit", None):
                    self.visit(self, td, idx, dest)
                else:
                    td["visited"].scatter_(1, dest[:,None], True)
                    td["done"] = td["visited"].all(-1)
                    td["action_mask"] = self.get_action_mask(td)
                td["reward"] = torch.zeros_like(dest, dtype=torch.float32)
                return td

            def _get_reward(self, td, actions):
                if getattr(self, "invalid", None) is not None and self.invalid.any():
                    raise ValueError("unserved customer cannot be served from depot")
                padded = torch.nn.functional.pad(actions, (1, 1))
                idx = td["road_row"]
                self.last_actions = actions.detach()
                metres = self.roads[idx[:,None], padded[:,:-1], padded[:,1:]].sum(-1)
                self.last_reward = -(metres / self.scales[idx]).float()
                return self.last_reward

        self.env = RoadEnv(check_solution=False, device=device)
        self.policy = RouteFinderPolicy(normalization="rms", encoder_use_prenorm=True,
                        encoder_use_post_layers_norm=True, parallel_gated_kwargs={"mlp_activation":"silu"}).to(device)
        if initialization == "transfer":
            compat = types.SimpleNamespace(__name__="pickle", Unpickler=CheckpointUnpickler, load=pickle.load)
            state = torch.load(self.checkpoint, map_location="cpu", pickle_module=compat, weights_only=False)["state_dict"]
            self.policy.load_state_dict({k.removeprefix("policy."):v for k,v in state.items() if k.startswith("policy.")}, strict=True)
        elif initialization != "scratch":
            raise ValueError(f"unknown initialization {initialization}")
        else:
            self.checkpoint = None

        class MeasuredRF(RouteFinderBase):
            def calculate_loss(self, *args, **kwargs):
                out = super().calculate_loss(*args, **kwargs)
                self.loss_components = {k: float(out[k].detach() if torch.is_tensor(out[k]) else out[k])
                                        for k in ("reinforce_loss", "bl_loss")}
                return out

        self.model = MeasuredRF(self.env, self.policy, normalize_reward="exponential", norm_operation="div",
                                     alpha=.25, optimizer_kwargs={"lr":3e-4,"weight_decay":1e-6}).to(device)
        self.optimizer = self.model.configure_optimizers()
        self.model.num_starts = self.starts
        self.amp = str(device).startswith("cuda")
        self.sync_gradients = None
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp, init_scale=128.)
        self.config = dict(author_batch=256, lr=3e-4, optimizer=type(self.optimizer).__name__, weight_decay=1e-6,
                           training_precision="16-mixed" if self.amp else "32", amp_initial_scale=128., starts=self.starts,
                           validation_augment=8, training_augment=1, source=self.source, clip_norm=1.,
                           training_fn="RouteFinderBase.shared_step",
                           validation_fn="routefinder.utils.evaluate", normalization="exponential, alpha=.25, div")

    def batch(self, tasks, train, accumulation=1, micro_index=0, loss_weight=None):
        from tensordict import TensorDict
        device, b, env = self.device, len(tasks), self.env
        def stack(items):
            return torch.from_numpy(np.stack(items)).to(device)
        env.roads = stack([t.matrices["shortest_distance_m"] for t in tasks])
        env.scales = env.roads.amax(dim=(1,2)).clamp_min(1.)
        vehicles = [json.loads(t.info["vehicle_json"]) for t in tasks]
        env.capacities = torch.tensor([v["cargo_capacity_cm3"] for v in vehicles], dtype=torch.float64, device=device)
        if getattr(env, "visit", None):
            env.capacity_threshold = env.capacities + 1e-6
            env.invalid = None
        env.demands = stack([t.nodes["demand_cm3"].to_numpy() for t in tasks])
        fields = dict(locs=stack([scaled_coordinates(t.nodes)[0] for t in tasks]).float(),
                      demand_linehaul=(env.demands[:,1:]/env.capacities[:,None]).float(),
                      backhaul_class=torch.zeros(b,1,device=device,dtype=torch.int32))
        if self.timed:
            env.shift = torch.tensor([v["operating_window_s"] for v in vehicles], dtype=torch.float64, device=device)
            env.travel = stack([t.matrices["shortest_distance_time_s"] for t in tasks])
            env.ready = stack([t.nodes["ready_s"].to_numpy() for t in tasks]).double()
            env.due = stack([t.nodes["due_s"].to_numpy() for t in tasks]).double()
            env.service = stack([t.nodes["service_s"].to_numpy() for t in tasks]).double()
            env.ready[:,0],env.due[:,0] = env.shift[:,0],env.shift[:,1]
            factor = 4.6 / (env.shift[:,1]-env.shift[:,0])
            fields["service_time"] = (env.service * factor[:,None]).float()
            fields["time_windows"] = ((torch.stack((env.ready,env.due),dim=-1) - env.shift[:,0,None,None])*factor[:,None,None]).float()
        td = TensorDict(fields, batch_size=[b], device=device)
        initial = env.reset(td.clone())
        if not initial["action_mask"][:,1:].all():
            raise ValueError("native RF forced first starts include an infeasible customer")
        self.model.train(train)
        if train:
            if micro_index == 0:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp), _limit_saved_activations(self):
                with ExitStack() as stack:
                    if getattr(self, "recompute", None):
                        stack.enter_context(self.recompute(self.policy.decoder))
                    out = self.model.shared_step(td, 0, "train")
            loss = out["loss"]
            weighted_loss = loss / accumulation if loss_weight is None else loss * loss_weight
            loss_value = record_forward(self, micro_index=micro_index, accumulation=accumulation,
                                        instances=b, starts=self.starts, actions=env.last_actions,
                                        rewards=env.last_reward, loss=loss, weighted_loss=weighted_loss)
            if hasattr(self, "start_replay"):
                self.start_replay(env.last_actions, env.last_reward, env.scales)
            self.scaler.scale(weighted_loss).backward()
            if hasattr(self, "finish_replay"):
                self.finish_replay()
            stats = dict(loss=loss_value, optimizer_step=False, **self.model.loss_components)
            if micro_index + 1 == accumulation:
                probe = next(self.policy.parameters())
                before = probe.detach().clone()
                # Reduce scaled gradients first so all ranks see the same overflow,
                # back off together and replay the entire effective batch.
                if self.sync_gradients is not None:
                    self.sync_gradients(self.policy)
                self.scaler.unscale_(self.optimizer)
                check_unscaled_gradients(self)
                norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1., error_if_nonfinite=True)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                stats.update(optimizer_step=True, grad_norm=norm.item(),
                             parameter_delta=(before - probe.detach()).abs().max().item())
            seq = env.last_actions.reshape(self.starts,b,-1).permute(1,0,2)
            rewards = env.last_reward.reshape(self.starts,b).T
            if self.starts in (500, 1000) and not self.timed:
                first = seq[:, :, 0].sort(dim=1).values
                if not torch.all(first == torch.arange(1, self.starts + 1, device=device)):
                    raise ValueError("Expected a distinct RF start at every customer")
        else:
            out = self.evaluate(self.model, initial, num_augment=8, num_starts=self.starts)
            seq = out["actions"].reshape(b,8*self.starts,-1)
            rewards = out["reward"].reshape(self.starts,8,b).permute(2,1,0).reshape(b,8*self.starts)
            if not torch.allclose(rewards.max(dim=1).values, out["max_aug_reward"]):
                raise ValueError("candidate/instance separation disagrees with native augmented reward")
            stats = None
        return seq.cpu().numpy(), rewards.cpu().numpy(), env.scales.cpu().numpy(), stats
