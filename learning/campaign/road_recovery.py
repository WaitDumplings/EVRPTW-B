"""Replay an entire failed effective batch before committing its Adam update."""
import numpy as np
import torch

from learning.resources import road
from .worker import rng_state, set_rng


def train_batch(adapter, rows, micro, acc, *, record_actions=False):
    runner = adapter.runner
    rng = rng_state()
    buffers = [(b, b.detach().clone()) for b in runner.policy.buffers()]
    amp = runner.scaler
    initially_fp32 = runner.fp32_train
    attempts = []
    adapter.recovery_evidence = attempts
    try:
        while True:
            scale = runner.scaler.get_scale()
            precision = "float32" if runner.fp32_train else "float16 mixed"
            decoder = "logaddexp" if adapter.stable_training else "author"
            try:
                rec = road.one_update(runner, rows, micro, acc, True, False,
                                      record_actions=record_actions or bool(attempts))
            except road.GradientOverflow as exc:
                attempts.append(dict(**exc.evidence, precision=precision, loss_scale=scale, decoder=decoder))
                if runner.fp32_train:
                    raise
            else:
                rec.update(training_precision=precision, loss_scale=scale, training_decoder=decoder)
                if attempts:
                    rec["precision_retries"] = attempts
                    if getattr(runner.policy.decoder, "audit_stability", False):
                        rec["decoder_diagnostic"] = dict(runner.policy.decoder.stability_stats)
                return rec

            # The exception is raised after unscaling and before clipping or Adam.step.
            # GradScaler.update clears its per-optimizer UNSCALED state for the retry.
            smaller = min(scale, 0.03125)
            amp.update(new_scale=smaller)
            scaler_state = amp.state_dict()
            scaler_state["_growth_tracker"] = 0
            amp.load_state_dict(scaler_state)
            runner.optimizer.zero_grad(set_to_none=True)
            set_rng(rng)
            py, array, cpu, cuda = rng_state()
            restored = (py == rng[0] and array[0] == rng[1][0] and np.array_equal(array[1], rng[1][1])
                        and array[2:] == rng[1][2:] and torch.equal(cpu, rng[2])
                        and len(cuda) == len(rng[3]) and all(torch.equal(a,b) for a,b in zip(cuda,rng[3])))
            attempts[-1]["all_rng_states_restored"] = restored
            if not restored:
                raise RuntimeError("failed to restore the RNG streams for the effective batch")
            with torch.no_grad():
                for b, before in buffers:
                    b.copy_(before)
            if scale > smaller:
                continue
            if not adapter.stable_training:
                adapter.enable_stable_training(compare_logits=True)
                continue
            runner.fp32_train = True
            runner.scaler = torch.amp.GradScaler("cuda", enabled=False)
    finally:
        runner.scaler = amp
        runner.fp32_train = initially_fp32
        if adapter.stable_training:
            runner.policy.decoder.audit_stability = False
