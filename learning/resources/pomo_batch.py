"""Native POMO batch training and testing with per-instance public road data."""
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import torch

from learning.pomo_cvrp_smoke import scaled_coordinates


class PomoRunner:
    model_name = "pomo"

    def __init__(self, deps, view, device, *, customers=100, starts=None, initialization="transfer"):
        starts = customers if starts is None else starts
        if not 2 <= starts <= customers:
            raise ValueError("POMO requires 2..customer_count distinct starts")
        src = deps / "POMO/NEW_py_ver/CVRP/POMO"
        sys.path[:0] = [str(src), str(src.parent), str(src.parent.parent)]
        from CVRPModel import CVRPModel
        from CVRPEnv import CVRPEnv
        from CVRPTrainer import CVRPTrainer
        from CVRPTester import CVRPTester

        self.train_batch = CVRPTrainer._train_one_batch
        self.test_batch = CVRPTester._test_one_batch
        self.source = "POMO/NEW_py_ver/CVRP/POMO/train_n100.py"
        self.checkpoint = src / "result/saved_CVRP100_model/checkpoint-30500.pt"
        self.device = device
        self.model = CVRPModel(embedding_dim=128, sqrt_embedding_dim=math.sqrt(128),
                               encoder_layer_num=6, qkv_dim=16, head_num=8, logit_clipping=10,
                               ff_hidden_dim=512, eval_type="argmax").to(device)
        if initialization == "transfer":
            with torch.serialization.safe_globals([set]):
                weights = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(weights["model_state_dict"], strict=True)
        elif initialization != "scratch":
            raise ValueError(f"unknown initialization {initialization}")
        else:
            self.checkpoint = None
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4, weight_decay=1e-6)
        self.config = dict(author_batch=64, lr=1e-4, optimizer="Adam", weight_decay=1e-6,
                           training_precision="float32", starts=starts, validation_augment=8,
                           training_augment=1, source=self.source,
                           training_fn="CVRPTrainer._train_one_batch",
                           validation_fn="CVRPTester._test_one_batch")
        class RoadEnv(CVRPEnv):
            def reset(self):
                result = super().reset()
                self.used_cm3 = torch.zeros_like(self.load, dtype=torch.float64)
                self.source_rows = torch.arange(self.batch_size) % len(self.capacities)
                return result

            def step(self, selected):
                state, reward, done = super().step(selected)
                idx = self.source_rows
                caps = self.capacities[idx, None]
                self.used_cm3.add_(self.demands[idx[:, None], selected]).masked_fill_(selected == 0, 0.)
                overload = self.used_cm3[..., None] + self.demands[idx, None, 1:] > caps[..., None] + 1e-6
                state.ninf_mask[..., 1:] = self.visited_ninf_flag[..., 1:].masked_fill(overload, -torch.inf)
                self.load = ((caps - self.used_cm3).clamp_min(0.) / caps).float()
                state.load = self.load
                return state, reward, done

            def _get_travel_distance(self):
                seq = self.selected_node_list
                idx = self.source_rows
                metres = self.roads[idx[:, None, None], seq[..., :-1], seq[..., 1:]].sum(-1)
                return (metres / self.scales[idx, None]).float()

        self.env = RoadEnv(problem_size=customers, pomo_size=starts)
        self.runner = SimpleNamespace(model=self.model, env=self.env, optimizer=self.optimizer,
                                      tester_params={"augmentation_enable": True, "aug_factor": 8})

    def batch(self, tasks, train):
        b = len(tasks)
        xy, scales = zip(*(scaled_coordinates(t.nodes) for t in tasks))
        env = self.env
        with torch.device(self.device):
            env.scales = torch.tensor(scales, dtype=torch.float64)
            env.capacities = torch.tensor([json.loads(t.info["vehicle_json"])["cargo_capacity_cm3"]
                                           for t in tasks], dtype=torch.float64)
            env.demands = torch.as_tensor(np.stack([t.nodes["demand_cm3"].to_numpy() for t in tasks]))
            env.roads = torch.as_tensor(np.stack([t.matrices["shortest_distance_m"] for t in tasks]))
            if (env.demands[:, 1:] > env.capacities[:,None] + 1e-6).any():
                raise ValueError("forced POMO start exceeds capacity")
            coords = torch.tensor(np.stack(xy), dtype=torch.float32)
            env.FLAG__use_saved_problems = True
            env.saved_index = 0
            env.saved_depot_xy, env.saved_node_xy = coords[:, :1], coords[:, 1:]
            env.saved_node_demand = (env.demands[:, 1:] / env.capacities[:, None]).float()
            if train:
                probe = next(self.model.parameters())
                before = probe.detach().clone()
                _, loss = self.train_batch(self.runner, batch_size=b)
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), math.inf, error_if_nonfinite=True)
                stats = {"loss": loss, "grad_norm": norm.item(),
                         "parameter_delta": (before - probe.detach()).abs().max().item()}
            else:
                with torch.inference_mode():
                    self.test_batch(self.runner, batch_size=b)
                stats = None
            aug = 1 if train else 8
            seq = env.selected_node_list.reshape(aug, b, env.pomo_size, -1).permute(1, 0, 2, 3).reshape(b, -1, env.selected_count)
            rewards = -env._get_travel_distance().reshape(aug, b, env.pomo_size).permute(1, 0, 2).reshape(b, -1)
            return seq.cpu().numpy(), rewards.cpu().numpy(), np.asarray(scales), stats
