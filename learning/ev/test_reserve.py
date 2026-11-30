"""Run with the pinned legacy checkout on PYTHONPATH."""
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

from learning.ev.smoke import as_legacy
from replay import InvalidRoute, evaluate
from EVRPTW_Benchmark.Reinforcement_Learning.EVRPTW_Env.env import EVRPTWVectorEnv


@pytest.mark.parametrize("station,kw", [(3, 10.), (4, 40.)])
@pytest.mark.parametrize("over_kwh", [0., 0.001])
def test_reserve_boundary_and_full_charge(station, kw, over_kwh):
    # Visit a customer before and after the charge to test accumulated energy.
    rows = [dict(node_idx=i, type=t, lon=i / 100., lat=40., demand_cm3=1,
                 ready_s=0, due_s=60000, service_s=0, charge_kw=p)
            for i, (t, p) in enumerate([("depot", 0), ("customer", 0), ("customer", 0),
                                        ("charging", 10), ("charging", 40)])]
    meters = np.full((5, 5), 1000.)
    np.fill_diagonal(meters, 0.)
    meters[0, 1] = 40000.
    meters[1, station] = (50. + over_kwh) * 1000.
    task = SimpleNamespace(nodes=pa.Table.from_pylist(rows), matrices={
        "shortest_distance_m": meters, "shortest_distance_time_s": meters / 20.},
        info=dict(instance_id="reserve-test", city="test", service_date="", day_type="weekday",
                  customer_count=2, problem_type="evrptw", vehicle_json=json.dumps(dict(
                      initial_soc=1., reserve_soc=.1, battery_capacity_kwh=100.,
                      specific_energy_kwh_per_km=1., operating_window_s=[0, 60000],
                      cargo_capacity_cm3=100))))
    env = EVRPTWVectorEnv(as_legacy(task))
    route = [[0, 1, station, 2, 0]]
    env.reset(seed=42)
    obs, *_ = env.step([1])
    if over_kwh:
        assert not obs["action_mask"][0, station]
        with pytest.raises(InvalidRoute, match="below reserve"):
            evaluate(task, route)
        return
    assert obs["action_mask"][0, station]
    trace = evaluate(task, route, trace=True)["routes"][0]["legs"][1]
    assert trace["arrival_kwh"] == pytest.approx(10.)
    assert trace["departure_s"] - trace["arrival_s"] == pytest.approx(90. * 3600 / kw)
    env.step([station])
    assert env.battery_used_kwh[0] == 0.
    assert env.current_time_s[0] == pytest.approx(trace["departure_s"])
    env.step([2])
    _, _, done, truncated, _ = env.step([0])
    assert done[0] and not truncated[0]
