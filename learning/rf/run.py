"""RouteFinder RF-TE on a single portable road instance (CVRP or VRPTW)."""
import argparse
import json
import pickle
import types
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import file_hash, load_view
from replay import evaluate
from learning.pomo_cvrp_smoke import scaled_coordinates


def inputs(task):
    from tensordict import TensorDict

    nodes = task.nodes
    vehicle = json.loads(task.info["vehicle_json"])
    def col(name):
        return torch.tensor(nodes[name].to_numpy().copy(), dtype=torch.float32)
    fields = {
        "locs": torch.tensor(scaled_coordinates(nodes)[0], dtype=torch.float32)[None],
        "demand_linehaul": (col("demand_cm3")[1:] / vehicle["cargo_capacity_cm3"])[None],
    }
    if task.info["problem_type"] == "vrptw":
        start, end = vehicle["operating_window_s"]
        windows = torch.stack((col("ready_s"), col("due_s")), dim=-1)
        windows[0] = torch.tensor([start, end])
        fields.update(time_windows=((windows - start) * 4.6 / (end-start))[None],
                      service_time=(col("service_s") * 4.6 / (end-start))[None])
    return TensorDict(fields, batch_size=[1])


def make_env(task):
    from routefinder.envs import MTVRPEnv

    distance = torch.from_numpy(np.array(task.matrices["shortest_distance_m"], copy=True))
    distance = distance / max(1., distance.max().item())
    times = task.matrices.get("shortest_distance_time_s")
    travel = distance
    if times is not None:
        start, end = json.loads(task.info["vehicle_json"])["operating_window_s"]
        travel = torch.from_numpy(np.array(times, copy=True)) * 4.6 / (end-start)

    class RoadEnv(MTVRPEnv):
        def get_action_mask(self, td):
            row = travel[td["current_node"]]
            begin = torch.maximum(td["current_time"] + row, td["time_windows"][..., 0])
            mask = ((begin <= td["time_windows"][..., 1])
                    & (begin + td["service_time"] + travel[:, 0] <= td["time_windows"][:, :1, 1])
                    & (td["used_capacity_linehaul"] + td["demand_linehaul"] <= td["vehicle_capacity"])
                    & ~td["visited"])
            at_depot = td["current_node"] == 0
            if (at_depot & ~mask[:, 1:].any(-1) & ~td["visited"][:, 1:].all(-1)).any():
                raise ValueError("An unserved customer cannot be served from depot")
            mask[:, 0] = ~at_depot | ~mask[:, 1:].any(-1)
            return mask

        def _step(self, td):
            prev, dest = td["current_node"], td["action"]
            idx = torch.arange(len(prev))
            length = td["current_route_length"] + distance[prev, dest, None]
            begin = torch.maximum(td["current_time"] + travel[prev, dest, None],
                                  td["time_windows"][idx, dest, 0, None])
            # Advance native state (visited, load and completion); calculate the mask
            # only after the road-state replacement.
            served = dest[:, None] != 0
            td["current_time"] = ((begin + td["service_time"][idx, dest, None]) * served).float()
            td["current_route_length"] = (length * served).float()
            td["used_capacity_linehaul"] = (td["used_capacity_linehaul"]
                                             + td["demand_linehaul"][idx, dest, None]) * served
            td["current_node"] = dest
            td["visited"].scatter_(1, dest[:, None], True)
            td["done"] = td["visited"][:, 1:].all(-1)
            td["reward"] = torch.zeros_like(dest, dtype=torch.float)
            td["action_mask"] = self.get_action_mask(td)
            return td

        def _get_reward(self, td, actions):
            padded = torch.nn.functional.pad(actions, (1, 1))
            return -distance[padded[:, :-1], padded[:, 1:]].sum(-1).float()

    return RoadEnv(check_solution=False)


class ArchivedSpec:
    """Old TorchRL spec metadata stored in Lightning hyperparameters."""
    pass


class CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torchrl.data.tensor_specs" and name in {
            "CompositeSpec", "BoundedTensorSpec", "UnboundedDiscreteTensorSpec",
            "UnboundedContinuousTensorSpec", "ContinuousBox",
        }:
            return ArchivedSpec
        return super().find_class(module, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--view", choices=["cvrp", "vrptw"], required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--random-init", action="store_true", help="Architecture smoke only")
    parser.add_argument("--train-smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from routefinder.models.policy import RouteFinderPolicy

    torch.manual_seed(0)
    torch.set_num_threads(1)
    task = load_view(args.instance, args.view)
    policy = RouteFinderPolicy(normalization="rms", encoder_use_prenorm=True,
                               encoder_use_post_layers_norm=True,
                               parallel_gated_kwargs={"mlp_activation": "silu"})
    if args.checkpoint:
        compat = types.SimpleNamespace(__name__="pickle", Unpickler=CheckpointUnpickler,
                                       load=pickle.load)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False,
                           pickle_module=compat)["state_dict"]
        policy.load_state_dict({k.removeprefix("policy."): v for k, v in state.items()
                                if k.startswith("policy.")}, strict=True)
    env = make_env(task)
    policy.train(args.train_smoke)
    with torch.set_grad_enabled(args.train_smoke):
        out = policy(env.reset(inputs(task)), env, phase="train" if args.train_smoke else "test",
                     num_starts=1, decode_type="sampling" if args.train_smoke else "greedy",
                     return_actions=True)
        routes, route = [], [0]
        for node in out["actions"][0].tolist() + [0]:
            if node:
                route.append(node)
            elif len(route) > 1:
                routes.append(route + [0])
                route = [0]
        result = dict(sha256=file_hash(args.instance), view=args.view,
                      initialization="checkpoint" if args.checkpoint else "random",
                      checkpoint_sha256=file_hash(args.checkpoint) if args.checkpoint else None,
                      instance_id=task.info["instance_id"], routes=routes, replay=evaluate(task, routes))
        if args.train_smoke:
            loss = -(out["reward"].detach() * out["log_likelihood"]).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            if norm <= 0:
                raise ValueError("No policy gradient")
            torch.optim.Adam(policy.parameters(), lr=1e-5).step()
            result.update(loss=loss.item(), gradient_norm=norm.item())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
