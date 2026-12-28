"""CPU-only runner contracts. The native CUDA author trainer is never constructed."""
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from . import runner


class ModulePatch:
    """Replace one module without undoing torch's unrelated lazy imports."""
    def __init__(self, name, module):
        self.name, self.module = name, module

    def start(self):
        self.previous = sys.modules.get(self.name)
        sys.modules[self.name] = self.module

    def stop(self):
        if self.previous is None:
            sys.modules.pop(self.name, None)
        else:
            sys.modules[self.name] = self.previous


def arguments(out, *extra, command="train"):
    return runner.parse_args([command, "--customers", "500", "--data-root", "/data", "--deps", "/deps",
        "--manifest", "/manifest.json", "--out", str(out), "--microbatch", "2", "--batch-size", "3",
        "--epochs", "2", "--val-every", "1", "--checkpoint-every", "2", *extra])


class ParameterTests(unittest.TestCase):
    def test_import_and_help_do_not_import_torch_or_adapters(self):
        code = "import sys; import learning.matnet_scale.runner; assert 'torch' not in sys.modules; assert 'adapters.paths' not in sys.modules"
        subprocess.run([sys.executable, "-B", "-c", code], cwd=runner.ROOT, check=True, capture_output=True)
        result = subprocess.run([sys.executable, "-B", "-m", "learning.matnet_scale", "--help"],
            cwd=runner.ROOT, check=True, capture_output=True, text=True)
        self.assertIn("prepare", result.stdout)

    def test_native_defaults_and_independent_validation_starts(self):
        args = arguments("/out")
        self.assertEqual((args.starts, args.val_starts, args.seed), (500, 500, 1234))
        args = arguments("/out", "--starts", "8", "--val-starts", "1")
        self.assertEqual((args.starts, args.val_starts), (8, 1))
        self.assertEqual(runner.TRAIN_COUNTS, {100: 10000, 500: 2000, 1000: 1000})

    def test_invalid_native_budgets_are_rejected(self):
        for option in (("--starts", "1"), ("--starts", "501"), ("--val-starts", "501"),
                       ("--microbatch", "0"), ("--batch-size", "0"), ("--epochs", "0"), ("--seed", "-1")):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments("/out", *option)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments("/out", "--probe-updates", "999999", command="probe")

    def test_output_cannot_write_data_dependencies_or_checkout(self):
        for path in ("/data/run", "/deps/run", str(runner.ROOT / "outputs/run")):
            with self.subTest(path=path), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments(path)

    def test_output_never_overwrites_or_allows_two_writers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run"
            lock = runner.OutputLock(path, False)
            try:
                with self.assertRaises(BlockingIOError):
                    runner.OutputLock(path, False)
            finally:
                lock.close()
            (path / "someone-elses-results.txt").write_text("preserve")
            with self.assertRaises(FileExistsError):
                runner.OutputLock(path, False)
            self.assertEqual((path / "someone-elses-results.txt").read_text(), "preserve")

    def test_best_retains_zero_feasible_and_uses_common_feasible_then_epoch(self):
        def row(name, distance):
            return dict(instance_id=name, feasible=distance is not None, distance_m=distance)
        zero = {50: [row("a", None)], 100: [row("a", None)]}
        self.assertEqual(runner.choose_best(zero)["epoch"], 50)
        history = {50: [row("a", 10), row("b", 20), row("c", None)],
                   100: [row("a", 9), row("b", None), row("c", 9999)]}
        result = runner.choose_best(history)
        self.assertEqual((result["epoch"], result["common_ids"]), (100, ["a"]))
        history[100][0]["distance_m"] = 10
        self.assertEqual(runner.choose_best(history)["epoch"], 50)


class JournalTests(unittest.TestCase):
    def test_prefix_rollback_preserves_tail_and_rejects_missing_original_log(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            journal = runner.Journal(folder / "events.sqlite")
            try:
                journal.add("update", 1, {"step": 0, "instance_ids": ["a"]})
                saved = journal.identity()
                journal.add("update", 1, {"step": 1, "instance_ids": ["b"]})
                discarded = journal.restore(saved, folder / "faults")
                self.assertEqual(len(discarded), 1)
                self.assertEqual(journal.identity(), saved)
                rollback = next((folder / "faults").glob("rollback-*.json"))
                self.assertEqual(runner.read(rollback)["discarded"][0]["payload"]["instance_ids"], ["b"])
                journal.db.execute("UPDATE events SET payload='{}' WHERE id=1")
                journal.db.commit()
                with self.assertRaises(ValueError):
                    journal.restore(saved, folder / "faults")
            finally:
                journal.close()


class CPUWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Hide GPUs before importing torch. These tests use a tiny CPU policy only.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            import numpy as np
            import torch
        except ImportError:
            raise unittest.SkipTest("CPU worker tests need the existing numpy/torch environment")
        if torch.cuda.is_initialized():
            raise unittest.SkipTest("run CPU contracts in a fresh process with CUDA_VISIBLE_DEVICES=''")
        cls.np, cls.torch = np, torch
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.manifest = dict(manifest_sha256="test-manifest", train=[dict(instance_id=f"t{i}") for i in range(5)],
                             val=[dict(instance_id=f"v{i}") for i in range(3)])
        self.sources = dict(source_sha256="test-source")
        torch, np = self.torch, self.np

        class TinyAdapter:
            def __init__(self, model, view, size, starts, batch, initialization, train_epochs):
                policy = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Dropout(.25), torch.nn.Linear(4, 1))
                self.runner = SimpleNamespace(policy=policy, starts=starts)
                self.optimizer = torch.optim.Adam(policy.parameters(), lr=4e-4, weight_decay=1e-6)
                self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, [2001, 2101], gamma=.1)
                self.starts, self.microbatch, self.stage = starts, batch, "initialization"
                self.decoder = SimpleNamespace(forward=self.training_forward)
                self.milestones = [2001, 2101]
                self.config = dict(lr=4e-4, weight_decay=1e-6, precision="float32")

            def training_forward(self):
                pass

            def update(self, rows, epoch, step):
                self.runner.policy.train()
                self.decoder.forward = self.training_forward
                self.stage = "train"
                self.optimizer.zero_grad()
                x = torch.randn(len(rows), 2)
                target = random.random() + float(np.random.random())
                loss = (self.runner.policy(x) - target).square().mean()
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(self.runner.policy.parameters(), float("inf")))
                parameter = next(self.runner.policy.parameters())
                before = parameter.detach().clone()
                self.optimizer.step()
                micro = min(len(rows), self.microbatch)
                if len(rows) % micro:
                    micro = math.gcd(len(rows), micro)
                return dict(instance_ids=[r["instance_id"] for r in rows], effective_batch=len(rows),
                    optimizer_steps=1, trajectories=len(rows) * self.starts, starts=self.starts,
                    microbatch=micro, accumulation=len(rows) // micro, loss_weight=len(rows),
                    loss=float(loss.detach()), reward=-float(loss.detach()), grad_norm=norm,
                    parameter_delta=float((parameter - before).detach().abs().max()),
                    learning_rate=self.optimizer.param_groups[0]["lr"], stage="train", truncated=0,
                    loss_components={"reinforce_loss": float(loss.detach())}, update_seconds=.01,
                    peak_allocated_mib=0., peak_reserved_mib=0.)

            def validate(self, row, seed):
                self.runner.policy.eval()
                self.decoder.forward = lambda: "evaluation"
                self.stage = "validation"
                random.random(); np.random.random(); torch.rand(1)
                distance = abs(float(sum(p.detach().sum() for p in self.runner.policy.parameters()))) + int(row["instance_id"][1:])
                feasible = row.get("feasible", True)
                return dict(instance_id=row["instance_id"], feasible=feasible,
                    distance_m=distance if feasible else None, starts=self.starts, augmentations=1)

            def end_epoch(self, epoch):
                self.scheduler.step()
                return dict(completed_epoch=epoch, milestones=self.milestones)

            def state_dict(self):
                return dict(policy=self.runner.policy.state_dict(), optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict())

            def load_state_dict(self, state):
                self.runner.policy.load_state_dict(state["policy"])
                self.optimizer.load_state_dict(state["optimizer"])
                self.scheduler.load_state_dict(state["scheduler"])

        self.adapter_type = TinyAdapter
        runtime = dict(python="cpu-test", torch=str(torch.__version__), torch_cuda=None, cudnn=None,
            numpy=np.__version__, gpu_name="CPU test substitute", gpu_capability=[0, 0], packages={},
            deterministic_algorithms=False, float32_matmul_precision="highest", cuda_matmul_tf32=False,
            cudnn_tf32=False, cudnn_benchmark=False, cublas_workspace=":4096:8")
        self.patches = [mock.patch.object(runner, "runtime_info", return_value=runtime),
                        ModulePatch("learning.campaign.road", SimpleNamespace(Adapter=TinyAdapter)),
                        mock.patch.object(torch.cuda, "synchronize", return_value=None)]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.temp.cleanup()

    def worker(self, name, *extra, command="train"):
        worker = runner.Worker(arguments(self.folder / name, *extra, command=command),
            copy.deepcopy(self.manifest), self.sources, self.torch, self.np)
        worker.render = worker.materialize
        return worker

    def assert_nested_equal(self, first, second):
        if self.torch.is_tensor(first):
            self.assertTrue(self.torch.equal(first, second))
        elif isinstance(first, dict):
            self.assertEqual(set(first), set(second))
            for key in first:
                self.assert_nested_equal(first[key], second[key])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                self.assert_nested_equal(a, b)
        elif isinstance(first, self.np.ndarray):
            self.assertTrue(self.np.array_equal(first, second))
        else:
            self.assertEqual(first, second)

    def test_validation_restores_all_rng_modes_starts_and_decoder_on_error(self):
        adapter = self.adapter_type("matnet-radar", "cvrp", 500, 8, 2, "scratch", 2)
        adapter.runner.policy.train()
        adapter.runner.policy[1].eval()  # Preserve mixed submodule modes too.
        before = runner.capture_rng(self.torch, self.np)
        modes = [m.training for m in adapter.runner.policy.modules()]
        forward = adapter.decoder.forward
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with runner.validation_state(adapter, 500, self.torch, self.np):
                self.assertEqual((adapter.starts, adapter.runner.starts), (500, 500))
                random.random(); self.np.random.random(); self.torch.rand(3)
                adapter.decoder.forward = "mutated"
                adapter.stage = "mutated"
                raise RuntimeError("interrupted")
        self.assert_nested_equal(before, runner.capture_rng(self.torch, self.np))
        self.assertEqual((adapter.starts, adapter.runner.starts, adapter.stage), (8, 8, "initialization"))
        self.assertEqual(modes, [m.training for m in adapter.runner.policy.modules()])
        self.assertEqual(adapter.decoder.forward, forward)
        zero = runner.validation(adapter, [dict(instance_id="v0", feasible=False)], 500, self.torch, self.np)
        self.assertEqual((zero["feasible"], zero["mean_km"], zero["rows"][0]["seed"]), (0, None, 5678))
        self.assert_nested_equal(before, runner.capture_rng(self.torch, self.np))

    def test_full_epochs_tail_and_scheduled_immutable_checkpoint(self):
        worker = self.worker("full")
        try:
            worker.run()
            updates = [r for _, _, _, r in worker.journal.rows("update")]
            self.assertEqual([r["effective_batch"] for r in updates], [3, 2, 3, 2])
            self.assertEqual(worker.state["exposures"], 10)
            self.assertEqual(worker.state["optimizer_steps"], 4)
            self.assertEqual(len(worker.journal.rows("validation")), 2)
            epoch = runner.read(worker.folder / "epochs/0001.json")
            expected = sum(r["loss"] * len(r["instance_ids"]) for r in updates[:2]) / 5
            self.assertAlmostEqual(epoch["loss"], expected)
            checkpoint = worker.folder / "checkpoints/epoch-0001.pt"
            original = runner.sha256_file(checkpoint)
            self.assertNotEqual(original, runner.sha256_file(worker.last))
            self.assertEqual(original, runner.read(worker.folder / "validation/0001.json")["checkpoint_sha256"])
            with self.assertRaises(ValueError):
                runner.immutable_checkpoint(worker.last, checkpoint)
            self.assertGreater(epoch["gpu_hours"], 0)
            self.assertTrue((worker.folder / "best.pt").is_file())
        finally:
            worker.close()

    def test_exact_resume_rolls_back_uncheckpointed_update_and_matches_baseline(self):
        baseline = self.worker("baseline")
        try:
            baseline.run()
            expected = copy.deepcopy(baseline.adapter.state_dict())
            expected_rng = runner.capture_rng(self.torch, self.np)
        finally:
            baseline.close()
        interrupted = self.worker("resumed")
        original_save = interrupted.save
        count = 0
        def fail_before_checkpoint():
            nonlocal count
            count += 1
            if count == 1:
                raise RuntimeError("simulated interruption after committed updates")
            original_save()
        interrupted.save = fail_before_checkpoint
        try:
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                interrupted.run()
            self.assertEqual(len(interrupted.journal.rows("update")), 2)
        finally:
            interrupted.close()
        restored = self.worker("resumed", "--resume")
        try:
            self.assertEqual(restored.state["step"], 0)
            self.assertEqual(len(restored.journal.rows("update")), 0)
            self.assertEqual(len(list((restored.folder / "faults").glob("rollback-*.json"))), 1)
            restored.run()
            self.assert_nested_equal(expected, restored.adapter.state_dict())
            self.assert_nested_equal(expected_rng, runner.capture_rng(self.torch, self.np))
            # Completion receipt is rebuilt if interrupted after saving phase=complete.
            (restored.folder / "complete.json").unlink()
        finally:
            restored.close()
        finished = self.worker("resumed", "--resume")
        try:
            finished.run()
            self.assertTrue((finished.folder / "complete.json").is_file())
        finally:
            finished.close()
        with self.assertRaises(ValueError):
            self.worker("resumed", "--resume", "--starts", "8")

    def test_probe_never_formal_and_collects_remote_measurements(self):
        worker = self.worker("probe", "--probe-updates", "1", "--probe-val-count", "1", command="probe")
        try:
            worker.run()
            result = runner.read(worker.folder / "probe.json")
            self.assertTrue(result["never_formal"])
            self.assertFalse(result["formal_training"])
            self.assertEqual(len(result["updates"]), 1)
            self.assertGreater(result["instances_per_second"], 0)
            self.assertEqual(result["probe_validation"]["val_count"], 1)
            self.assertGreater(result["probe_validation"]["seconds"], 0)
            self.assertFalse((worker.folder / "complete.json").exists())
            self.assertFalse((worker.folder / "best.pt").exists())
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
