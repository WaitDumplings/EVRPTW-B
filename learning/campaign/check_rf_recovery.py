"""CPU-only transactional RF AMP tests; no datasets, model training or CUDA use."""
import copy
import math
import random
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .rf_recovery import (RFGradientOverflow, check_unscaled_gradients, effective_batch,
                          record_forward, _rng_state, _same_rng)


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.75, -0.25]))
        self.register_buffer("visits", torch.zeros((), dtype=torch.int64))


def seed():
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)


def make(scale=8.0):
    policy = TinyPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, weight_decay=1e-6)
    normalizer = SimpleNamespace(t=12, alpha=0.25, norm_vals=SimpleNamespace(cvrp=-4.0, vrptw=0.0))
    runner = SimpleNamespace(policy=policy, optimizer=optimizer,
                             scaler=torch.amp.GradScaler("cpu", init_scale=scale), device="cpu")
    return SimpleNamespace(runner=runner, normalizer=normalizer), [dict(instance_id=f"instance-{i:03d}") for i in range(256)]


def operation(adapter, *, overflow_above=None, always_overflow=False, mismatch=False,
              loss_nan=False, foreign_error=False):
    runner, norm = adapter.runner, adapter.normalizer
    calls = []

    def perform():
        calls.append(runner.scaler.get_scale())
        runner.optimizer.zero_grad(set_to_none=True)
        losses = []
        for part in range(2):
            runner.policy.visits.add_(1)
            actions = torch.randint(0, 101, (128, 5))
            rewards = -(torch.rand(128) + random.random() + float(np.random.random()) + 1)
            if mismatch and len(calls) > 1 and part == 1:
                actions[0, 0] += 1
            norm.norm_vals.cvrp = (1-norm.alpha)*norm.norm_vals.cvrp + norm.alpha*float(rewards.mean())
            norm.t += 1
            features = torch.tensor([float(rewards.mean()) / abs(norm.norm_vals.cvrp), float(runner.policy.visits)])
            loss = (runner.policy.weight*features).sum()
            if loss_nan:
                loss = loss * math.nan
            record_forward(runner, micro_index=part, accumulation=2, instances=128, starts=100,
                           actions=actions, rewards=rewards, loss=loss, weighted_loss=loss/2)
            runner.scaler.scale(loss/2).backward()
            losses.append(float(loss.detach()))
            if foreign_error:
                raise RuntimeError("unrelated data/replay failure")
        if always_overflow or (overflow_above is not None and runner.scaler.get_scale() > overflow_above):
            runner.policy.weight.grad[0] = math.inf
        runner.scaler.unscale_(runner.optimizer)
        check_unscaled_gradients(runner)
        grad = torch.nn.utils.clip_grad_norm_(runner.policy.parameters(), 1.0, error_if_nonfinite=True)
        runner.scaler.step(runner.optimizer)
        runner.scaler.update()
        return dict(losses=losses, grad_norm=float(grad))

    return perform, calls


def assert_nested_equal(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right))
        for key in left:
            assert_nested_equal(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_nested_equal(test, a, b)
    else:
        test.assertEqual(left, right)


class RecoveryTests(unittest.TestCase):
    def test_finite_path_exactly_matches_native_success(self):
        baseline, rows = make()
        wrapped, _ = make()
        run, calls = operation(baseline)
        seed()
        expected = run()
        expected_rng = _rng_state()
        run_wrapped, wrapped_calls = operation(wrapped)
        seed()
        actual, receipt = effective_batch(wrapped, rows, run_wrapped)
        self.assertEqual(actual, expected)
        self.assertIsNone(receipt)
        self.assertEqual(calls, wrapped_calls)
        self.assertTrue(_same_rng(expected_rng, _rng_state()))
        assert_nested_equal(self, baseline.runner.policy.state_dict(), wrapped.runner.policy.state_dict())
        assert_nested_equal(self, baseline.runner.optimizer.state_dict(), wrapped.runner.optimizer.state_dict())
        self.assertEqual(baseline.runner.scaler.state_dict(), wrapped.runner.scaler.state_dict())

    def test_overflow_retries_all_instances_and_restores_all_mutable_state(self):
        baseline, rows = make(scale=4)
        recovered, _ = make(scale=8)
        run_baseline, _ = operation(baseline)
        seed()
        expected = run_baseline()
        expected_rng = _rng_state()
        run_recovered, calls = operation(recovered, overflow_above=4)
        seed()
        actual, receipt = effective_batch(recovered, rows, run_recovered)
        self.assertEqual(calls, [8, 4])
        self.assertEqual(actual, expected)
        self.assertEqual(receipt["retries"], 1)
        self.assertEqual(receipt["actual_adam_steps"], 1)
        self.assertEqual(receipt["skipped_logical_updates"], 0)
        self.assertEqual(receipt["instance_ids"], [r["instance_id"] for r in rows])
        self.assertEqual(receipt["extra_raw_instance_computations"], 256)
        self.assertEqual(receipt["successful_forward_trace"], receipt["attempts"][0]["forward_trace"])
        self.assertEqual(receipt["attempts"][0]["actual_adam_steps"], 0)
        self.assertGreater(receipt["failed_compute_seconds"], 0)
        self.assertEqual(recovered.normalizer.t, 14)
        self.assertEqual(recovered.runner.policy.visits.item(), 2)
        self.assertEqual(vars(baseline.normalizer.norm_vals), vars(recovered.normalizer.norm_vals))
        self.assertTrue(_same_rng(expected_rng, _rng_state()))
        assert_nested_equal(self, baseline.runner.policy.state_dict(), recovered.runner.policy.state_dict())
        assert_nested_equal(self, baseline.runner.optimizer.state_dict(), recovered.runner.optimizer.state_dict())
        self.assertEqual(baseline.runner.scaler.state_dict(), recovered.runner.scaler.state_dict())

    def test_repeated_native_backoff_keeps_single_adam_update(self):
        adapter, rows = make(scale=16)
        run, calls = operation(adapter, overflow_above=2)
        seed()
        _, receipt = effective_batch(adapter, rows, run)
        self.assertEqual(calls, [16, 8, 4, 2])
        self.assertEqual(receipt["retries"], 3)
        self.assertEqual(receipt["extra_raw_instance_computations"], 768)
        self.assertTrue(all(v["step"].item() == 1 for v in adapter.runner.optimizer.state.values()))

    def test_retry_limit_restores_state_and_never_steps_adam(self):
        adapter, rows = make()
        original = copy.deepcopy(adapter.runner.policy.state_dict())
        run, calls = operation(adapter, always_overflow=True)
        seed()
        rng = _rng_state()
        with self.assertRaises(RFGradientOverflow) as caught:
            effective_batch(adapter, rows, run, max_retries=2)
        self.assertEqual(calls, [8, 4, 2])
        self.assertTrue(caught.exception.evidence["exhausted"])
        self.assertEqual(adapter.runner.optimizer.state, {})
        assert_nested_equal(self, original, adapter.runner.policy.state_dict())
        self.assertEqual(adapter.normalizer.t, 12)
        self.assertTrue(_same_rng(rng, _rng_state()))

    def test_changed_retry_actions_are_rejected_before_adam(self):
        adapter, rows = make()
        before = adapter.runner.policy.weight.detach().clone()
        run, calls = operation(adapter, overflow_above=4, mismatch=True)
        seed()
        with self.assertRaisesRegex(RuntimeError, "changed actions"):
            effective_batch(adapter, rows, run)
        self.assertEqual(calls, [8, 4])
        self.assertTrue(torch.equal(before, adapter.runner.policy.weight))
        self.assertEqual(adapter.runner.optimizer.state, {})

    def test_nonfinite_forward_loss_is_fatal_not_retried(self):
        adapter, rows = make()
        run, calls = operation(adapter, loss_nan=True)
        with self.assertRaisesRegex(FloatingPointError, "nonfinite RF loss"):
            effective_batch(adapter, rows, run)
        self.assertEqual(len(calls), 1)
        self.assertEqual(adapter.runner.optimizer.state, {})

    def test_unrelated_failure_is_not_caught(self):
        adapter, rows = make()
        run, calls = operation(adapter, foreign_error=True)
        with self.assertRaisesRegex(RuntimeError, "unrelated data/replay failure"):
            effective_batch(adapter, rows, run)
        self.assertEqual(len(calls), 1)
        self.assertEqual(adapter.runner.optimizer.state, {})

    def test_finite_elements_but_overflowing_norm_is_not_amp_recovery(self):
        adapter, _ = make()
        runner = adapter.runner
        runner.scaler.scale(runner.policy.weight.sum()).backward()
        runner.policy.weight.grad.fill_(1e30)
        runner.scaler.unscale_(runner.optimizer)
        check_unscaled_gradients(runner)
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            torch.nn.utils.clip_grad_norm_(runner.policy.parameters(), 1.0, error_if_nonfinite=True)
        self.assertEqual(runner.scaler.get_scale(), 8)
        self.assertEqual(runner.optimizer.state, {})


if __name__ == "__main__":
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU tests must not start with an initialized CUDA context")
    result = unittest.main(exit=False)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU tests initialized CUDA")
    raise SystemExit(not result.result.wasSuccessful())
