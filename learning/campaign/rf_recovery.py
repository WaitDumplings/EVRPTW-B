"""RF-only AMP overflow recovery without skipping an effective-batch update.

The successful numerical path is unchanged. On confirmed non-finite gradient
elements, native GradScaler skips Adam and backs off its scale; all mutable
forward state and RNG streams are restored before the same effective batch is
recomputed. No precision/decoder/optimizer fallback is permitted.
"""
import copy
import hashlib
import json
import math
import random
import time

import numpy as np
import torch


MAX_RETRIES = 8


class RFGradientOverflow(FloatingPointError):
    def __init__(self, evidence):
        super().__init__("RF AMP non-finite gradients; Adam was not called")
        self.evidence = evidence


def _fingerprint(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return dict(shape=list(array.shape), dtype=str(array.dtype),
                sha256=hashlib.sha256(array.tobytes(order="C")).hexdigest())


def record_forward(runner, *, micro_index, accumulation, instances, starts,
                   actions, rewards, loss, weighted_loss):
    """Compare retried sampling before backward or any possible Adam step."""
    loss_value, weighted_value = float(loss.detach()), float(weighted_loss.detach())
    if not math.isfinite(loss_value) or not math.isfinite(weighted_value):
        raise FloatingPointError("nonfinite RF loss; loss-scale recovery is not applicable")
    record = dict(micro_index=micro_index, accumulation=accumulation, instances=instances,
                  starts=starts, actions=_fingerprint(actions), rewards=_fingerprint(rewards),
                  loss=loss_value, weighted_loss=weighted_value)
    trace = getattr(runner, "_rf_attempt_trace", None)
    expected = getattr(runner, "_rf_expected_trace", None)
    if expected is not None:
        if micro_index >= len(expected) or record != expected[micro_index]:
            raise RuntimeError("RF retry changed actions, rewards, loss, or microbatch identity before Adam")
        if micro_index + 1 == accumulation and len(expected) != accumulation:
            raise RuntimeError("RF retry changed the effective-batch microbatch count")
    if trace is not None:
        if len(trace) != micro_index:
            raise RuntimeError("RF forward trace is out of microbatch order")
        trace.append(record)
    return loss_value


def check_unscaled_gradients(runner):
    """Called immediately after unscale_; finite gradients are never modified.

    A norm-only overflow with finite elements is deliberately left to the
    original strict clipping operation; it is not misclassified as AMP overflow.
    """
    named = [(name, p.grad) for name, p in runner.policy.named_parameters() if p.grad is not None]
    if not named:
        raise FloatingPointError("RF update has no gradients")
    finite = torch.stack([torch.isfinite(gradient).all() for _, gradient in named])
    if bool(finite.all()):
        return
    if not runner.scaler.is_enabled():
        raise FloatingPointError("RF non-finite gradients with GradScaler disabled")
    bad = [(name, gradient) for (name, gradient), ok in zip(named, finite.cpu().tolist()) if not ok]
    evidence = dict(loss_scale_before=runner.scaler.get_scale(),
                    nonfinite_gradient_tensors=len(bad),
                    nonfinite_gradient_elements={name: int((~torch.isfinite(g)).sum()) for name, g in bad})

    # unscale_ has already registered found_inf. The public native scaler path
    # must skip optimizer.step, including Adam's step counter and weight decay.
    def forbid_adam(*_):
        raise RuntimeError("GradScaler attempted Adam with non-finite RF gradients")

    guard = runner.optimizer.register_step_pre_hook(forbid_adam)
    try:
        runner.scaler.step(runner.optimizer)
    finally:
        guard.remove()
    runner.scaler.update()
    evidence["loss_scale_after"] = runner.scaler.get_scale()
    expected = evidence["loss_scale_before"] * runner.scaler.get_backoff_factor()
    if not (math.isfinite(evidence["loss_scale_after"]) and evidence["loss_scale_after"] > 0
            and evidence["loss_scale_after"] == expected < evidence["loss_scale_before"]):
        raise RuntimeError("RF GradScaler did not perform its native backoff")
    evidence["actual_adam_steps"] = 0
    raise RFGradientOverflow(evidence)


def _rng_state():
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda


def _set_rng(state):
    py, numpy, cpu, cuda = state
    random.setstate(py)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    if cuda:
        torch.cuda.set_rng_state_all(cuda)


def _same_rng(left, right):
    return (left[0] == right[0] and left[1][0] == right[1][0]
            and np.array_equal(left[1][1], right[1][1]) and left[1][2:] == right[1][2:]
            and torch.equal(left[2], right[2]) and len(left[3]) == len(right[3])
            and all(torch.equal(a, b) for a, b in zip(left[3], right[3])))


def effective_batch(adapter, rows, operation, *, max_retries=MAX_RETRIES):
    """Return operation's result and optional recovery receipt; never skip rows."""
    runner, normalizer = adapter.runner, adapter.normalizer
    if normalizer is None:
        raise ValueError("RF recovery cannot wrap another model family")
    if not isinstance(max_retries, int) or not 0 <= max_retries <= MAX_RETRIES:
        raise ValueError("RF recovery is bounded to at most eight retries")
    ids = [row["instance_id"] for row in rows]
    rng = _rng_state()
    norm_state = copy.deepcopy(dict(t=normalizer.t, alpha=normalizer.alpha, norm_vals=vars(normalizer.norm_vals)))
    buffers = [(buffer, buffer.detach().clone()) for buffer in runner.policy.buffers()]
    failures, reference = [], None
    actual_steps = 0

    def count_adam(*_):
        nonlocal actual_steps
        actual_steps += 1

    handle = runner.optimizer.register_step_pre_hook(count_adam)
    previous_trace = getattr(runner, "_rf_attempt_trace", None)
    previous_expected = getattr(runner, "_rf_expected_trace", None)
    adapter.recovery_evidence = failures
    try:
        while True:
            runner._rf_attempt_trace = []
            runner._rf_expected_trace = reference
            scale = runner.scaler.get_scale()
            started = time.perf_counter()
            try:
                result = operation()
            except RFGradientOverflow as exc:
                if actual_steps:
                    raise RuntimeError("RF overflow occurred after an Adam update") from exc
                trace = copy.deepcopy(runner._rf_attempt_trace)
                if not trace or sum(item["instances"] for item in trace) != len(rows):
                    raise RuntimeError("RF overflow did not cover the complete effective batch") from exc
                if reference is None:
                    reference = trace
                elif trace != reference:
                    raise RuntimeError("RF retry changed the original effective-batch forwards") from exc
                evidence = dict(exc.evidence, retry_index=len(failures),
                                failed_compute_seconds=time.perf_counter()-started,
                                forward_trace=trace, raw_instances_recomputed=len(rows))
                failures.append(evidence)
                runner.optimizer.zero_grad(set_to_none=True)
                _set_rng(rng)
                normalizer.t, normalizer.alpha = norm_state["t"], norm_state["alpha"]
                vars(normalizer.norm_vals).clear()
                vars(normalizer.norm_vals).update(copy.deepcopy(norm_state["norm_vals"]))
                with torch.no_grad():
                    for buffer, before in buffers:
                        buffer.copy_(before)
                evidence["all_rng_states_restored"] = _same_rng(_rng_state(), rng)
                evidence["reward_normalizer_restored"] = (
                    normalizer.t == norm_state["t"] and normalizer.alpha == norm_state["alpha"]
                    and vars(normalizer.norm_vals) == norm_state["norm_vals"])
                evidence["policy_buffers_restored"] = all(torch.equal(b, before) for b, before in buffers)
                if not all(evidence[k] for k in ("all_rng_states_restored", "reward_normalizer_restored", "policy_buffers_restored")):
                    raise RuntimeError("RF effective-batch state restoration failed") from exc
                if len(failures) > max_retries:
                    raise RFGradientOverflow(dict(exhausted=True, max_retries=max_retries,
                                                  attempts=failures, actual_adam_steps=0)) from exc
                continue
            if actual_steps != 1:
                raise RuntimeError(f"RF effective batch committed {actual_steps} Adam updates instead of one")
            if reference is not None and runner._rf_attempt_trace != reference:
                raise RuntimeError("RF successful retry differs from the failed effective batch")
            if [row["instance_id"] for row in rows] != ids:
                raise RuntimeError("RF recovery changed the original instance IDs")
            receipt = None
            if failures:
                receipt = dict(kind="native_gradscaler_backoff_same_effective_batch", retries=len(failures),
                               max_retries=max_retries, attempts=failures, successful_loss_scale=scale,
                               loss_scale_after_update=runner.scaler.get_scale(), precision="16-mixed",
                               actual_adam_steps=1, skipped_logical_updates=0, instance_ids=ids,
                               instance_ids_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                               successful_forward_trace=copy.deepcopy(runner._rf_attempt_trace),
                               actions_rewards_losses_identical=True,
                               extra_raw_instance_computations=len(rows)*len(failures),
                               failed_compute_seconds=math.fsum(f["failed_compute_seconds"] for f in failures))
            return result, receipt
    finally:
        handle.remove()
        runner._rf_attempt_trace = previous_trace
        runner._rf_expected_trace = previous_expected
