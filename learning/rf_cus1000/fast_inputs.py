"""Per-rank CPU prefetch and independent replay for the Cus1000 RF trainer."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from learning.campaign.pr import Trainer
from learning.resources.pomo_rf_measure import check_batch
from runtime import file_hash, load_view


def _identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _read_one(row):
    """Use the same source reader and digest on every visit, including retries."""
    path = Path(row["path"])
    identity = _identity(path)
    if file_hash(path) != row["sha256"]:
        raise ValueError(f"source checksum mismatch: {row['instance_id']}")
    task = load_view(path, "cvrp")
    if (task.info["instance_id"] != row["instance_id"] or task.info["customer_count"] != 1000
            or task.info["city"] != row["city"] or identity != _identity(path)):
        raise ValueError(f"unexpected or changed published input: {row['instance_id']}")
    return task, identity


def _replay_one(task, row, seq, reward, scale):
    case, = check_batch([task], [row], [seq], [reward], [scale])
    if case["candidates"] != 1000 or case["feasible_candidates"] != 1000:
        raise ValueError(f"Incomplete or infeasible training replay: {row['instance_id']}")
    return case


class PrefetchedTrainer(Trainer):
    """Read one local batch ahead. Replay every start while backward runs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.job != "rf-cvrp" or self.starts != 1000 or self.config["customer_count"] != 1000:
            raise ValueError("PrefetchedTrainer requires Cus1000 RF CVRP with 1000 starts")
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="rf-cpu")
        self._pending = {}
        self._next = ()
        self.runner.start_replay = self._start_replay
        self.runner.finish_replay = self._finish_replay

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._pending.clear()

    def prefetch(self, local_next_rows):
        """Called before update. Prioritize the current read before queuing the next."""
        self._next = tuple(dict(row) for row in local_next_rows)

    @staticmethod
    def _key(row):
        return row["path"], row["instance_id"], row["sha256"], row["city"]

    def _submit(self, rows):
        for row in rows:
            key = self._key(row)
            if key not in self._pending:
                self._pending[key] = self._pool.submit(_read_one, dict(row))

    def _read(self, rows):
        self.stage("input_adapter")
        self._submit(rows)
        tasks = []
        for row in rows:
            task, identity = self._pending.pop(self._key(row)).result()
            if identity != _identity(Path(row["path"])):
                raise ValueError(f"Input changed after prefetch: {row['instance_id']}")
            tasks.append(task)
        self._submit(self._next)
        self._next = ()
        return tasks

    def _start_replay(self, actions, rewards, scales):
        """Copy on the calling thread. Pool workers only receive CPU arrays."""
        if self._snapshot is not None:
            raise RuntimeError("Multiple replay submissions for a single RF forward")
        tasks, rows = self._current
        b = len(rows)
        seq = actions.detach().cpu().numpy().reshape(self.starts, b, -1).transpose(1, 0, 2)
        reward = rewards.detach().cpu().numpy().reshape(self.starts, b).T
        scale = scales.detach().cpu().numpy()
        self._snapshot = (seq, reward, scale)
        self._checks = [self._pool.submit(_replay_one, *args)
                        for args in zip(tasks, rows, seq, reward, scale, strict=True)]

    def _finish_replay(self):
        """Called after backward and before Adam or the AMP overflow decision."""
        if self._snapshot is None or self._cases is not None:
            raise RuntimeError("Unexpected RF replay boundary")
        self.stage("road_replay")
        self._cases = [future.result() for future in self._checks]

    def _batch(self, rows, train, part=0, parts=1, weight=1.0):
        if not train:
            return super()._batch(rows, train, part, parts, weight)
        self._current = (self._read(rows), rows)
        self._checks = []
        self._cases = self._snapshot = None
        try:
            actions, rewards, scales, stats = self.runner.batch(
                self._current[0], True, parts, part, loss_weight=weight)
            if self._cases is None or not all(
                np.array_equal(x, y)
                for x, y in zip((actions, rewards, scales), self._snapshot, strict=True)
            ):
                raise RuntimeError("RF replay not completed or rollout changed after submission")
            stats["reward"] = float(rewards.mean(axis=1, dtype="float64").mean())
            return self._cases, stats
        finally:
            # A retried AMP forward must launch fresh checks for the same input.
            for future in self._checks:
                future.cancel()
            self._checks = self._snapshot = self._current = self._cases = None
