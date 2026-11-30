"""Check road feature units on a deliberately asymmetric example."""

import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from .run import inputs


def test_road_units_and_direction():
    nodes = pa.table(
        {
            "lat": [42.0, 41.0, 43.0],
            "lon": [-87.0, -88.0, -89.0],
            "demand_cm3": [0, 14, 20],
            "ready_s": [0, 150, 120],
            "due_s": [0, 230, 220],
            "service_s": [0, 30, 20],
        }
    )
    vehicle = {"cargo_capacity_cm3": 40, "operating_window_s": [100, 300]}
    dist = np.array([[0, 50, 30], [31, 0, 28], [25, 29, 0]])
    times = np.array([[0, 60, 25], [41, 0, 25], [13, 22, 0]])
    task = SimpleNamespace(
        nodes=nodes,
        info={"problem_type": "vrptw", "vehicle_json": json.dumps(vehicle)},
        matrices={"shortest_distance_m": dist, "shortest_distance_time_s": times},
    )
    x = inputs(task)
    np.testing.assert_allclose(x["locs"][0], [[0.5, 1], [0, 0.5], [1, 0]])
    np.testing.assert_allclose(x["distance_matrix"][0], dist)
    np.testing.assert_allclose(x["demand_linehaul"][0], [0.35, 0.5])
    np.testing.assert_allclose(x["duration_matrix"][0] * 60, times)
    np.testing.assert_allclose(x["service_time"][0] * 60, [0, 30, 20])
    np.testing.assert_allclose(
        x["time_windows"][0] * 60 + 100, [[100, 300], [150, 230], [120, 220]]
    )
