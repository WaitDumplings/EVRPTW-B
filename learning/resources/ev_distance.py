"""Account for the public distance view when the team drops customerless trips."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np


@contextmanager
def public_distance_contract():
    from EVRPTW_Benchmark.Reinforcement_Learning.EVRPTW_Env.env import EVRPTWVectorEnv
    from EVRPTW_Benchmark.Reinforcement_Learning.EVRPTW_Env.env_fast import EVRPTWVectorEnvFast

    base = EVRPTWVectorEnv
    original_reset = base.reset
    original_action = base._apply_action

    def reset(env, *args, **kwargs):
        env.public_driven_km = np.zeros(env.n_traj, dtype=np.float64)
        env.public_discarded_km = np.zeros(env.n_traj, dtype=np.float64)
        env.public_discarded_dispatches = np.zeros(env.n_traj, dtype=np.int32)
        return original_reset(env, *args, **kwargs)

    def step_action(env, trajectory, destination):
        if env.objective_config.is_cost:
            raise ValueError("This adapter implements only the public distance objective")
        origin = int(env.last[trajectory])
        env.public_driven_km[trajectory] += env.distance_km[origin, destination]
        # The distance-mode upstream route exporter discards exactly these
        # closed trips. Its physical transition, resource reset and mask stay native.
        omitted = 0.0
        route = env.current_routes[trajectory]
        if destination == 0 and len(route) > 1 and not env.route_has_customer[trajectory]:
            omitted = sum(float(env.distance_km[i, j]) for i, j in zip(route, [*route[1:], 0]))
        reward = original_action(env, trajectory, destination)
        if omitted:
            env.public_discarded_km[trajectory] += omitted
            env.public_discarded_dispatches[trajectory] += 1
            env.objective_distance_km[trajectory] -= omitted
            reward += omitted / env.reward_objective_scale if env.normalize_reward else omitted
        return reward

    def attach_info(original):
        def make_info(env, mask):
            info = original(env, mask)
            info["public_driven_km"] = env.public_driven_km.copy()
            info["public_discarded_km"] = env.public_discarded_km.copy()
            info["public_discarded_dispatches"] = env.public_discarded_dispatches.copy()
            return info
        return make_info

    with ExitStack() as stack:
        stack.enter_context(patch.object(base, "reset", reset))
        stack.enter_context(patch.object(base, "_apply_action", step_action))
        for cls in (base, EVRPTWVectorEnvFast):
            stack.enter_context(patch.object(cls, "_make_info", attach_info(cls._make_info)))
        yield
