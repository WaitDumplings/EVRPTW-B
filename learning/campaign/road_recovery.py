"""Replay an entire failed effective batch before committing its Adam update."""
import torch

from learning.resources import road
from .worker import rng_state, set_rng


def train_batch(adapter, rows, micro, acc):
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
                rec = road.one_update(runner, rows, micro, acc, True, False, record_actions=bool(attempts))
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
