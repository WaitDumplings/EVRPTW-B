"""Replay identical physical actions through the native and public distance contracts."""
import json
from contextlib import nullcontext

import numpy as np

from ev_distance import public_distance_contract
from ev_profile import OBJ, OUT, audit, native, read_case


def audit_measured_rewards():
    rows = {row["instance_id"]:row for row in json.loads((OUT/"manifest.json").read_text())["train"]}
    result = []
    directory = OUT/"ev/public-distance"
    checks = [("lin","lin"), ("chen","soft"), ("chen","hard"), ("terran","ppo")]
    for name, stage in checks:
        found = []
        for path in sorted(directory.glob(f"{name}*-train-b*-cuda.json")):
            receipt = json.loads(path.read_text())
            if receipt["status"]!="complete" or receipt["args"]["batch"]<2:
                continue
            for update in receipt["trainer_rows"]:
                if update["warmup"] or update["stage"]!=stage:
                    continue
                for c in update["cases"]:
                    parts = c.get("reward_components",{})
                    if not parts or c["instance_id"] in {x["instance_id"] for x in found}:
                        continue
                    task, inst = read_case(rows[c["instance_id"]])
                    scale = float(np.median(inst.distance_matrix_km[0,1:101]+inst.distance_matrix_km[1:101,0]))
                    raw_m = sum(float(task.matrices["shortest_distance_m"][a,b])
                                for route in c["routes"] for a,b in zip(route,route[1:]))
                    raw = raw_m / (1000*scale)
                    if name=="terran":
                        expected, observed = -raw, parts["undiscounted_reward_sum"]
                    else:
                        extra = parts["station_visit_penalty"] if name=="lin" else parts["soft_auxiliary_total"]
                        expected, observed = raw+extra+parts["incomplete_penalty"], c["native_shaped_training_cost"]
                    assert abs(expected-observed)<1e-4
                    found.append(dict(instance_id=c["instance_id"], scale_km=scale, independent_route_m=raw_m,
                                      source_receipt=path.name, stage=stage, model=name, reconstructed=expected,
                                      observed=observed, difference=observed-expected))
                    if len(found)==2: break
                if len(found)==2: break
            if len(found)==2: break
        assert len(found)==2, (name,stage)
        result.extend(found)
    (directory/"reward-check.json").write_text(json.dumps(result,indent=2)+"\n")


def run(row, contract):
    task, inst = read_case(row)
    with public_distance_contract() if contract else nullcontext():
        env = native("common.stage2_data").make_envs([inst], n_traj=1, info_level="light", objective_config=OBJ)[0]
        obs, info = env.reset(seed=1234)
        actions, masks, rewards = [], [], []
        omitted = 0
        for step in range(env.max_steps):
            mask = obs["action_mask"][0]
            masks.append(np.packbits(mask).tobytes().hex())
            stations = [int(i) for i in env.station_nodes if mask[i]]
            customers = [i for i in np.flatnonzero(mask) if 1 <= i <= len(inst.customers)]
            if env.route_has_customer[0] and mask[0] and 85 <= env.served_customers[0] < 100:
                action = 0
            elif stations and 85 <= env.served_customers[0] < 100 and omitted < 2:
                action = max(stations,key=lambda i:inst.shortest_time_matrix_s[env.last[0],i])
            elif customers:
                action = min(customers, key=lambda i:inst.distance_matrix_km[env.last[0],i])
            elif mask[0]:
                action = 0
            else:
                action = stations[0]
            omitted += int(action == 0 and env.last[0] != 0 and not env.route_has_customer[0])
            assert mask[action]
            actions.append(int(action))
            obs, reward, term, trunc, info = env.step([action])
            rewards.append(float(reward[0]))
            if term[0] or trunc[0]:
                break
        routes = env.get_routes()[0]
        data = dict(actions=actions, masks=masks, reward=sum(rewards), routes=routes,
                    scale=env.reward_objective_scale, objective_m=1000*float(info["objective_distance_km"][0]))
        if contract:
            data["audit"] = audit(task, inst, info, routes, 0)
        return data


if __name__ == "__main__":
    rows = json.loads((OUT/"manifest.json").read_text())["train"]
    result = []
    for row in rows:
        before, after = run(row, False), run(row, True)
        assert before["actions"] == after["actions"] and before["masks"] == after["masks"] and before["routes"] == after["routes"]
        a = after["audit"]
        if not a["discarded_station_only_trips"] or not a["replay"]["valid"]:
            continue
        assert a["distance_agrees"]
        assert np.isclose(a["driven_road_m"],before["objective_m"])
        assert np.isclose((after["reward"]-before["reward"])*after["scale"]*1000, a["discarded_station_only_m"], atol=0.05)
        result.append(dict(instance_id=row["instance_id"],same_masks_actions_routes=True, action_count=len(after["actions"]),
                      before_objective_m=before["objective_m"], before_reward=before["reward"], after_reward=after["reward"],
                      distance_scale_km=after["scale"], **{k:v for k,v in a.items() if k!="instance_id"}))
        if len(result) == 2:
            break
    assert len(result) == 2
    (OUT/"ev/public-distance/empty-trip-check.json").write_text(json.dumps(result,indent=2)+"\n")
    audit_measured_rewards()
