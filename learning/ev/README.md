# EV policy integration smoke

Run from the benchmark root with the released dataset reader configured. Requires PyTorch, PyArrow, NumPy, Gymnasium and the dependencies of the legacy policies. The compatible WaitDumplings/EVRPTW_DB_ICLR revision is 09ffe9dba09f9c21c70be3590e721b0a605ffec4.

```sh
python learning/ev/smoke.py lin "$INSTANCE" --legacy "$EVRPTW_DB_ICLR"
python learning/ev/smoke.py chen "$INSTANCE" --legacy "$EVRPTW_DB_ICLR"
python learning/ev/smoke.py terran "$INSTANCE" --legacy "$EVRPTW_DB_ICLR"
```

The bridge uses the directed shortest-distance path and its own driving time, converts meters to kilometers, derives arc energy from the supplied consumption rate and preserves effective station powers. The environment represents the energy available above reserve as usable battery capacity. This preserves consumed kWh and linear charging time. The environment normalizes coordinates, demand and time from the resulting instance. The unused legacy package-count field is zero-filled.

All examples use random initialization, seed 42 and one local optimizer update. Lin uses the published sum aggregator. Chen uses the team's energy-aware hard-stage variant. TERRAN uses the team's updated agent and its observation batcher. Lin and Chen use four sampled steps to exercise the policy gradient. TERRAN uses a single actor-critic transition to exercise its action and value heads. These debug losses are for gradient checks. Full original training schedules and checkpoint accuracy require separate experiments.

After the update each agent greedily decodes until termination or a bounded horizon. Routes are taken from the respective environment, including its completion or return rules, then checked by the benchmark's independent replay. A valid result establishes route feasibility for this smoke only. The JSON examples contain exact routes, gradient norms and replay outcomes.

Pass `--checkpoint PATH` for greedy inference without any optimizer update. Checkpoint inference restores the matching policy architecture from metadata and strictly loads its state dictionary. TERRAN stable-cost checkpoints require economic-cost state features and are incompatible with this distance environment. Each report identifies the instance and checkpoint by SHA-256 and distinguishes a gradient smoke from checkpoint inference. The physical environment explicitly optimizes distance on the designated path. Auxiliary penalties in the truncated debug losses are inherited method-specific signals.
