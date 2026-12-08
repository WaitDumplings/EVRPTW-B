"""Profile the accepted EV team trainers using public Cus100 Parquet and raw replay."""
import argparse
import hashlib
import importlib
import inspect
import json
import os
import resource
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DEPS = Path(os.environ.get("EVB_DEPS", ROOT / ".deps")).resolve()
TEAM = DEPS / "learning/EVRPTW_DB_ICLR"
PACKAGE = "EVRPTW_Benchmark.Reinforcement_Learning"
OUT = ROOT / "outputs/cus100-2080ti"
OBJ = {"mode": "distance", "objective_distance_source": "distance_matrix_km"}
os.environ.setdefault("EVRPTWD_READER", str(DEPS / "learning/EVRPTW-D-HF"))
sys.path[:0] = [str(ROOT), str(TEAM), str(TEAM / "EVRPTW_Core")]
from learning.ev.smoke import as_legacy
from replay import InvalidRoute, evaluate
from runtime import load_view


class PilotComplete(Exception):
    pass


def read_case(row):
    task = load_view(Path(row["path"]), "evrptw")
    inst = as_legacy(task)
    inst.raw["charging_policy"] = {"charging_power_derating_factor": 1.0}
    # The independent verifier reads this alias. Without it its fallback is 40 km/h.
    inst.raw["running_time_shortest_matrix_s"] = task.matrices["shortest_distance_time_s"]
    nodes = task.nodes.to_pylist()
    assert inst.instance_id == row["instance_id"] and len(inst.customers) == 100
    assert np.array_equal(inst.shortest_time_matrix_s, task.matrices["shortest_distance_time_s"])
    assert np.allclose(inst.distance_matrix_km * 1000, task.matrices["shortest_distance_m"], rtol=1e-12)
    assert np.array_equal(inst.demands_cm3, [n["demand_cm3"] for n in nodes if n["type"] == "customer"])
    return task, inst


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def native(name):
    return importlib.import_module(PACKAGE + "." + name)


def digest_matrix(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def audit(task, inst, info, routes, idx):
    routes = [[int(n) for n in route] for route in routes]
    distance = sum(float(task.matrices["shortest_distance_m"][i, j])
                   for route in routes for i, j in zip(route, route[1:]))
    metrics = dict(instance_id=inst.instance_id, routes=routes, n_customers=len(inst.customers),
                   road_matrix_sha256=digest_matrix(task.matrices["shortest_distance_m"]),
                   native_success=bool(info["success"][idx]),
                   native_distance_km=float(info["objective_distance_km"][idx]),
                   road_route_m=distance, served=int(info["served_customers"][idx]))
    try:
        metrics["replay"] = evaluate(task, routes)
    except InvalidRoute as exc:
        metrics["replay"] = {"valid": False, "reason": str(exc)}
    metrics["distance_agrees"] = abs(distance - metrics["native_distance_km"] * 1000) < 1.0
    metrics.update(driven_road_m=float(info["public_driven_km"][idx]) * 1000,
                   discarded_station_only_m=float(info["public_discarded_km"][idx]) * 1000,
                   discarded_station_only_trips=int(info["public_discarded_dispatches"][idx]))
    assert np.allclose(np.asarray(info["public_driven_km"]) - info["public_discarded_km"],
                       info["objective_distance_km"], atol=1e-7, rtol=1e-10)
    if metrics["replay"].get("valid") and bool(info["success"][idx]) and not metrics["distance_agrees"]:
        raise ValueError(f"Public replay distance disagrees with native distance: {metrics}")
    return metrics


class Recorder:
    def __init__(self, args, manifest):
        self.args = args
        self.rows = manifest["train"]
        self.tasks = {}
        self.sample_count = 0
        self.start = None
        self.calls = 0
        self.steps = []
        self.history = []
        self.config = {}
        self.payload = None
        self.stage_counts = {}
        label = "lin-ema" if args.model == "lin" and args.mode == "train" and args.lin_phase == "ema" else args.model
        if args.model == "terran" and args.mode == "train" and args.ppo_minibatches != 1:
            label += f"-mb{args.ppo_minibatches}"
        if args.model == "terran" and args.mode == "train" and args.ppo_step_chunk != 4:
            label += f"-chunk{args.ppo_step_chunk}"
        self.path = OUT / "ev" / "public-distance" / f"{label}-{args.mode}-b{args.batch}-{args.device}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, **extra):
        data = dict(command=[sys.executable, *sys.argv], args=vars(self.args), config=self.config, distance_contract="customer_routes_v2",
                    source_commit="09ffe9dba09f9c21c70be3590e721b0a605ffec4",
                    trainer_rows=self.history, **extra)
        dest = self.path.with_suffix(".tmp")
        dest.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")
        dest.replace(self.path)

    def begin(self):
        sync(self.args.device)
        if self.args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.start = time.perf_counter()
        self.steps = []
        self.baseline = []
        self.batch_data = {}
        self.reward_parts = {}

    def sample(self, count=None):
        if count is not None:
            # Training and baseline-probe draws use the same upstream pool API.
            # Identify the source line by its local caller statement, including refresh probes.
            statement = inspect.getframeinfo(sys._getframe(1)).code_context[0]
            if "args.batch_size" in statement:
                self.begin()
        items = []
        for _ in range(count or 1):
            row = self.rows[self.sample_count % len(self.rows)]
            self.sample_count += 1
            started = time.perf_counter()
            task, inst = read_case(row)
            if self.start is not None:
                self.batch_data[inst.instance_id] = time.perf_counter() - started
            self.tasks[inst.instance_id] = task
            items.append(inst)
        assert len({i.instance_id for i in items}) == len(items)
        return items if count is not None else items[0]

    def captured(self, envs, infos, steps, exhausted, stage, cost=None):
        self.payload = envs, infos, steps.detach(), exhausted.detach(), stage, cost

    def optimizer(self, factory, *args, **kwargs):
        opt = factory(*args, **kwargs)
        self.config["optimizer_class"] = type(opt).__name__
        self.config["optimizer_groups"] = [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups]

        def pre(optimizer, _args, _kwargs):
            params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
            self.grad = torch.stack([p.grad.detach().norm() for p in params]).norm()
            self.probe = params[0]
            self.before = self.probe.detach().clone()

        def post(optimizer, _args, _kwargs):
            delta = float((self.probe.detach() - self.before).abs().max())
            magnitude = float(self.grad)
            if not np.isfinite(magnitude):
                raise ValueError("nonfinite optimizer gradient")
            self.steps.append(dict(grad_norm_after_clipping=magnitude, first_parameter_max_delta=delta))
            expected = 3 * min(self.args.batch, self.args.ppo_minibatches) if self.args.model == "terran" else 1
            if len(self.steps) != expected:
                return
            sync(self.args.device)
            elapsed = time.perf_counter() - self.start
            cuda = self.args.device == "cuda"
            alloc = torch.cuda.max_memory_allocated() if cuda else 0
            reserved = torch.cuda.max_memory_reserved() if cuda else 0
            envs, infos, steps, exhausted, stage, costs = self.payload
            stage_index = self.stage_counts.get(stage, 0)
            self.stage_counts[stage] = stage_index + 1
            cases = []
            for i, (env, info) in enumerate(zip(envs, infos)):
                inst = env.unwrapped.instance
                success = np.asarray(info["success"]).astype(bool)
                ix = int(np.flatnonzero(success)[0]) if np.any(success) else 0
                routes = env.unwrapped.get_routes()
                task = self.tasks[inst.instance_id]
                case = audit(task, inst, info, routes[ix], ix)
                case.update(candidate_index=ix, native_success_count=int(success.sum()),
                            candidates=int(success.size), steps_min=int(steps[i].min()),
                            steps_max=int(steps[i].max()), horizon_exhausted=int(exhausted[i].sum()),
                            native_truncated=int(np.asarray(env.unwrapped.truncated).sum()),
                            native_terminated=int(np.asarray(env.unwrapped.terminated).sum()))
                if costs is not None:
                    case["native_shaped_training_cost"] = float(costs[i, ix])
                if self.reward_parts:
                    case["reward_components"] = {name: float(value[i, ix]) for name,value in self.reward_parts.items()
                                                 if value.ndim == 2 and tuple(value.shape) == tuple(steps.shape)}
                if self.args.model == "terran":
                    passed = 0
                    for j in np.flatnonzero(success):
                        try:
                            result = evaluate(task, routes[j])
                        except InvalidRoute:
                            continue
                        if abs(result["distance_m"] - info["objective_distance_km"][j]*1000) > 1.0:
                            raise ValueError("Another successful PPO candidate has a different public road distance")
                        passed += 1
                    case["all_success_candidates_raw_verified"] = passed
                    expected = -np.asarray(info["objective_distance_km"])/env.unwrapped.reward_objective_scale
                    actual = self.reward_parts["undiscounted_reward_sum"][i].cpu().numpy()
                    if success.any():
                        case["max_success_reward_scale_error"] = float(np.abs(actual[success]-expected[success]).max())
                        if case["max_success_reward_scale_error"] > 1e-3:
                            raise ValueError(f"Successful PPO trajectory reward disagrees with public km: {case['max_success_reward_scale_error']}")
                cases.append(case)
            assert len({c["instance_id"] for c in cases}) == len(cases) == self.args.batch
            read_times = {c["instance_id"]: self.batch_data.get(c["instance_id"]) for c in cases}
            if stage_index and any(value is None for value in read_times.values()):
                raise ValueError("Timed batch did not reread all constituent Parquet records")
            self.history.append(dict(stage=stage, warmup=stage_index == 0, seconds=elapsed,
                                     instances=len(cases), peak_allocated_bytes=alloc,
                                     process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                     peak_reserved_bytes=reserved, optimizer_steps=self.steps,
                                     baseline=self.baseline, read_seconds_by_instance=read_times, cases=cases))
            print("pilot", stage, stage_index, round(elapsed, 3), flush=True)
            self.save(status="running")
            target = (1 + self.args.measured) * (2 if self.args.model == "chen" else 1)
            if len(self.history) >= target:
                raise PilotComplete

        opt.register_step_pre_hook(pre)
        opt.register_step_post_hook(post)
        return opt


def train(rec, tmp):
    args = rec.args
    count = args.measured + 1
    with ExitStack() as stack:
        if args.model == "terran":
            module = native("TERRAN.trainer")
            cfg = module.load_config(TEAM / "EVRPTW_Benchmark/Reinforcement_Learning/TERRAN/configs/cus100_terran.yaml")
            cfg.update(output_dir=tmp, objective=OBJ)
            cfg["data"].update(train_dataset_path="public-manifest", num_charging_stations=10, async_instance_prefetch=False)
            cfg["env"].update(matrix_mode="canonical", charging_mode="station_power_full")
            cfg["training"].update(epochs=count, num_envs_per_gpu=args.batch, rollout_steps=444,
                                   ppo_step_chunk_size=args.ppo_step_chunk, num_minibatches=args.ppo_minibatches)
            cfg["evaluation"].update(eval_interval=0, eval_path=None)
            rec.config["trainer"] = str(module.__file__)
            rec.config["config"] = cfg
            collect = module.collect_rollout
            def measured_collect(agent, envs, **kw):
                rec.begin()
                result = collect(agent, envs, **kw)
                rec.reward_parts = {"undiscounted_reward_sum": (result.rewards * result.valid).sum(0).detach()}
                rec.captured(envs, result.final_infos, result.trajectory_steps, result.rollout_budget_exhausted, "ppo")
                return result
            stack.enter_context(patch.object(module, "FixedDatasetInstancePool", lambda **kw: rec))
            stack.enter_context(patch.object(module, "collect_rollout", measured_collect))
            invoke = lambda: module.train_from_config(cfg, args.seed, device=args.device)
        else:
            module = native(("EVRPTW_RL" if args.model == "lin" else "DRL_TS") + ".train")
            argv = ["--dataset-path", "public-manifest", "--output-dir", tmp, "--batch-size", str(args.batch),
                    "--baseline-eval-size", "2", "--seed", str(args.seed), "--device", args.device]
            if args.model == "lin":
                argv += ["--iterations", str(count), "--ema-warmup-steps",
                         "1000" if args.lin_phase == "ema" else "0", "--baseline-eval-interval", "999999"]
            else:
                argv += ["--epochs", "2", "--batches-per-epoch", str(count), "--soft-stage-fraction", "0.5"]
            stack.enter_context(patch.object(sys, "argv", [module.__file__, *argv]))
            parsed = module.parse_args()
            rec.config.update(trainer=module.__file__, trainer_cli=argv, config=vars(parsed))
            stack.enter_context(patch.object(module, "Stage2TaskPool", lambda **kw: rec))
            rollout = module.rollout
            def measured_rollout(model, envs, **kw):
                result = rollout(model, envs, **kw)
                if kw["decode_type"] == "sampling":
                    stage = (("lin-ema" if args.lin_phase == "ema" else "lin") if args.model == "lin"
                             else "soft" if kw["soft_constraints"] else "hard")
                    rec.captured(envs, result.infos, result.trajectory_steps, result.rollout_budget_exhausted,
                                 stage, result.training_cost.detach())
                    rec.reward_parts = {k:v.detach() for k,v in getattr(result,"training_cost_components",{}).items()}
                elif rec.start is not None:
                    rec.baseline = [dict(instance_id=e.unwrapped.instance.instance_id,
                        success=int(np.asarray(info["success"]).sum()), served=int(np.asarray(info["served_customers"]).min()),
                        truncated=int(np.asarray(e.unwrapped.truncated).sum()),
                        terminated=int(np.asarray(e.unwrapped.terminated).sum()),
                        driven_road_m=float(info["public_driven_km"][0])*1000,
                        discarded_station_only_m=float(info["public_discarded_km"][0])*1000,
                        public_objective_m=float(info["objective_distance_km"][0])*1000)
                        for e, info in zip(envs, result.infos)]
                return result
            stack.enter_context(patch.object(module, "rollout", measured_rollout))
            invoke = module.main
        factory = module.build_adamw_optimizer
        stack.enter_context(patch.object(module, "build_adamw_optimizer", lambda *a, **kw: rec.optimizer(factory, *a, **kw)))
        try:
            invoke()
        except PilotComplete:
            return
        raise RuntimeError("Trainer ended before all intended measured cycles")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["lin", "chen", "terran"])
    p.add_argument("mode", choices=["train", "val", "trainval", "baseline"])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--measured", type=int, default=2)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--lin-phase", choices=["ema", "rollout"], default="rollout")
    p.add_argument("--ppo-minibatches", type=int, choices=[1,4], default=1)
    p.add_argument("--ppo-step-chunk", type=int, choices=[4,64], default=4)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.device == "cuda":
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "GPU-2b152219-8d5f-2a1c-c230-df45655d433a"
    manifest = json.loads((OUT / "manifest.json").read_text())
    rec = Recorder(args, manifest)
    from ev_distance import public_distance_contract
    try:
        with public_distance_contract():
            if args.mode == "train":
                with tempfile.TemporaryDirectory(prefix="evb-training-") as tmp:
                    train(rec, tmp)
            elif args.mode == "baseline":
                from ev_baseline import measure
                measure(rec)
            else:
                from ev_validation import validate
                validate(rec, manifest)
        rec.save(status="complete")
    except Exception as error:
        rec.save(status="error", error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
