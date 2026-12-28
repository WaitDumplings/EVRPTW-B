"""CPU regression checks for the Cus1000 schedule, short batch and restart cursor."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from learning.campaign.protocol import digest, permutation, read
from learning.rf_cvrp import train
from learning.rf_cus1000.parallel import Workers


class Schedule(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(instance_id=str(i)) for i in range(1000)]
        self.workers = Workers(0, 1, True)
        # One CPU worker emulates a batch of 24 as four forwards of six.
        self.args = SimpleNamespace(cpu=True, smoke=False, global_batch=24, microbatch=6,
                                    accumulation=4, lr=1e-4, pause_after=50)

    def trainer(self):
        trainer = self.workers.trainer(self.args, self.rows)
        self.addCleanup(trainer.close)
        return trainer

    def test_learning_rates(self):
        initial = None
        for lr in (1e-4, 5e-5):
            self.args.lr = lr
            trainer = self.trainer()
            if initial is None:
                initial = trainer.policy.state_dict()
            torch.testing.assert_close(trainer.policy.state_dict(), initial, rtol=0, atol=0)
            self.assertEqual(trainer.config["updates_per_epoch"], 42)
            self.assertEqual(trainer.config["total_updates"], 42000)
            self.assertEqual(trainer.config["lr"], lr)
            self.assertEqual(trainer.scheduler.base_lrs, [lr])
            optimizer = trainer.runner.optimizer
            expected = lr
            for epoch in range(1, 1001):
                self.assertEqual(optimizer.param_groups[0]["lr"], expected, f"epoch {epoch}")
                optimizer.step()
                trainer.end_epoch(epoch)
                if epoch in (900, 983):
                    expected *= .1

    def test_four_rank_shards(self):
        # Simulate the all-gather only. Each call still computes its own local shard.
        workers = self.workers
        trainer = self.trainer()
        workers.world = 4
        for size in (24, 16):
            rows = self.rows[-size:]
            shards = [[r["instance_id"] for r in rows[rank::4]] for rank in range(4)]
            gathered = [(ids, 1., -1., 0, 1., {}) for ids in shards]
            for rank, ids in enumerate(shards):
                workers.rank = rank
                receipt = dict(instance_ids=ids, feasible_candidates=len(ids)*1000,
                               loss=1., reward=-1., parameter_delta=1., grad_norm=1.,
                               microbatch_sizes=[len(ids)])
                with (patch.object(workers, "gather", return_value=gathered),
                      patch.object(trainer, "update", return_value=receipt) as step):
                    result = workers.update(trainer, rows, 50)
                    step.assert_called_once_with(rows[rank::4], 50, 0)
                    self.assertEqual(result["rank_ids"], shards)
                    self.assertEqual(result["microbatches"], [size // 4])

    def test_short_batch_and_resume(self):
        trainer, workers = self.trainer(), self.workers
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = self.args.out = Path(tmp.name)
        for directory in ("validation", "checkpoints"):
            (out / directory).mkdir()
        meta = dict(run_id="synthetic", config=dict(train_count=1000, global_batch=24, trainer=trainer.config))
        state = dict(epoch=1, offset=0, history=[], partial=[])
        full = dict(instances=24, memory=[{}], retries=0, loss=0., reward=0., epoch_seconds=1.)
        for epoch in range(1, 50):
            state["partial"] = [full] * 41 + [dict(full, instances=16)]
            trainer.runner.optimizer.step()
            trainer.training_updates = epoch * 42
            train.finish_epoch(state, trainer, meta["config"])

        # Resume immediately before the final 16 examples of epoch 50.
        state.update(offset=984, partial=[full] * 41)
        trainer.training_updates += 41
        train.save(out, meta, dict(state, offset=983), trainer, workers)
        with self.assertRaises(ValueError):
            train.restore(out, meta, trainer, workers)
        train.save(out, meta, state, trainer, workers)
        rng = torch.rand(5)
        trainer = self.trainer()
        wrong_lr = dict(trainer.config, lr=5e-5)
        for wrong in (dict(meta, run_id="foreign"), dict(meta, config=dict(meta["config"], trainer=wrong_lr))):
            with self.assertRaises(ValueError):
                train.restore(out, wrong, trainer, workers)
        restored = train.restore(out, meta, trainer, workers)
        self.assertEqual(restored, state)
        self.assertTrue(torch.equal(torch.rand(5), rng))

        weights = []

        def batch(rows, training, part, parts, weight):
            weights.append(weight)
            last = part + 1 == parts
            if last:
                # Exercise real Adam state serialization without a full rollout.
                p = next(trainer.policy.parameters())
                p.grad = torch.ones_like(p)
                trainer.runner.optimizer.step()
                trainer.runner.optimizer.zero_grad()
            cases = [dict(**row, candidates=1000, feasible_candidates=1000,
                          max_reward_error_m=0., replay={"distance_m": 1000.}) for row in rows]
            return cases, dict(optimizer_step=last, grad_norm=1., parameter_delta=1., loss=part+1,
                               reward=-1., reinforce_loss=part+1, bl_loss=0.)

        val = [dict(instance_id=f"v{i}", city="synthetic", sha256=f"{i:064x}") for i in range(300)]
        report = dict(val_count=300, feasible=300, mean_km=1., seconds=1.,
                      rows=[dict(**r, input_sha256=r["sha256"], seed=5678+i, feasible=True,
                                 distance_m=1000.) for i, r in enumerate(val)])
        data = dict(train=self.rows, val=val)
        with patch.object(trainer, "_batch", batch), patch.object(train, "validate", return_value=report) as validate:
            train.train(self.args, workers, trainer, data, meta, restored)
            resumed = self.trainer()
            cursor = train.restore(out, meta, resumed, workers)
            self.assertEqual((cursor["epoch"], cursor["offset"], cursor["partial"]), (51, 0, []))
            # Re-entering a published boundary must reuse its validation.
            train.train(self.args, workers, resumed, data, meta, cursor)
            validate.assert_called_once()
        self.assertEqual(weights, [6/16, 6/16, 4/16])
        self.assertEqual(read(out / "status.json")["rank_ids"], [[str(i) for i in permutation(1000, 50)[984:]]])
        self.assertAlmostEqual(cursor["history"][-1]["loss"], (6 + 12 + 12)/1000)
        self.assertAlmostEqual(cursor["history"][-1]["reward"], -16/1000)
        pause = read(out / "pauses/0050.json")
        self.assertEqual((pause["epoch"], pause["next_epoch"], pause["updates"]), (50, 51, 2100))
        for key, name in (("last", "last.pt"), ("best", "best.pt"), ("validation", "validation/0050.json")):
            self.assertEqual(pause[key + "_sha256"], digest(out / name))
        self.assertFalse((out / "complete.json").exists())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
