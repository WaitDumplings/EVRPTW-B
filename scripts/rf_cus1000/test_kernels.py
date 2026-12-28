"""Data-free RF pointer parity. Add --gpu for CUDA AMP and the Triton kernels."""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

GPU = __name__ == "__main__" and "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
elif __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from rl4co.utils import decoding
from routefinder.models import RouteFinderPolicy
from tensordict import TensorDict

from learning.rf_cus1000.capacity import visit
from learning.rf_cus1000.recompute import recompute_pointer
from learning.rf_cus1000.saved_mask import Map


class Kernels(unittest.TestCase):
    def test_pointer(self):
        device = "cuda" if GPU else "cpu"
        torch.manual_seed(1234)
        decoder = RouteFinderPolicy().decoder.to(device)
        embeddings = torch.randn(2, 1001, 128, device=device, requires_grad=True)
        legal = torch.rand(2000, 1001, device=device) < .6
        legal[:, :2] = True
        zero = torch.zeros(2000, 1, device=device)
        weights = torch.randn(2000, device=device)

        def run(pressure):
            torch.manual_seed(5678)
            decoder.zero_grad(set_to_none=True)
            embeddings.grad = None
            state = TensorDict(dict(
                current_node=torch.arange(1, 1001, device=device).repeat_interleave(2),
                used_capacity_backhaul=zero, used_capacity_linehaul=zero + .3,
                vehicle_capacity=zero + 1, current_route_length=zero, current_time=zero,
                distance_limit=zero + float("inf"), action_mask=legal,
            ), batch_size=[2000])
            context = nullcontext() if pressure is None else recompute_pointer(decoder)
            # Force storage branches without allocating gigabytes of filler.
            with patch("torch.cuda.memory_allocated", return_value=(pressure or 0) * 2**20):
                with context, torch.autocast("cuda", enabled=GPU, dtype=torch.float16):
                    cache = decoder._precompute_cache(embeddings)
                    sampler = decoding.Sampling(num_starts=1000, tanh_clipping=10.)
                    for _ in range(2):  # shared K/V, distinct actions and masks
                        sampler.step(*decoder(state, cache, 1000), td=state)
                        action = state["action"]
                        self.assertTrue(state["action_mask"].gather(1, action[:, None]).all())
                        state["current_node"] = action
                        state["action_mask"] = state["action_mask"].scatter(1, action[:, None], False)
                    scores = torch.stack(sampler.logprobs)
                    loss = (scores * weights).sum()
                loss.backward()
            grads = {k: p.grad for k, p in decoder.named_parameters() if p.grad is not None}
            grads["embeddings"] = embeddings.grad
            self.assertTrue(all(g.isfinite().all() and g.abs().sum() > 0 for g in grads.values()))
            rng = torch.cuda.get_rng_state() if GPU else torch.get_rng_state()
            return torch.stack(sampler.actions), scores.detach(), grads, rng

        native = run(None)
        # CPU exercises full recomputation. CUDA also tests retained and bit-packed maps.
        for pressure in ((0, 6000, 9000) if GPU else (9000,)):
            with self.subTest(mib=pressure):
                torch.testing.assert_close(run(pressure), native, rtol=0, atol=0)

    @unittest.skipUnless(GPU, "pass --gpu to exercise the CUDA kernels")
    def test_visit_and_saved_mask(self):
        torch.manual_seed(1234)
        for batch in (4, 6, 8):  # last shard, regular shard, eight-view validation
            with self.subTest(batch=batch), torch.device("cuda"):
                rows, width = 1000 * batch, 1001
                idx = torch.arange(batch).repeat(1000)
                dest = torch.arange(rows) % width
                threshold = torch.full((batch,), 8. + 1e-6, dtype=torch.double)
                demand = torch.rand(batch, width, dtype=torch.double) * 10
                demand[:, :3] = 0
                demand[:, 3] = threshold
                used = torch.rand(rows, 1, dtype=torch.double) * 10
                used[::3] = 8. + 1e-6
                used[1::3] = 8. + 1.01e-6
                used[dest == 0] = 0
                seen = torch.rand(rows, width) < .8
                seen[::10] = True
                seen[::7] = False
                seen[0] = True
                seen[0, 99] = False
                demand[0, 99] = 20  # unserved and impossible even at depot
                env = SimpleNamespace(invalid=None, capacity_threshold=threshold, demands=demand)
                td = dict(visited=seen.clone(), used_cm3=used)
                visit(env, td, idx, dest)
                seen.scatter_(1, dest[:, None], True)
                legal = ~seen & (used + demand[idx] <= threshold[idx, None])
                blocked = ~legal[:, 1:].any(-1)
                invalid = (dest == 0) & blocked & ~seen[:, 1:].all(-1)
                legal[:, 0] = (dest != 0) | blocked
                self.assertTrue(invalid[0])
                torch.testing.assert_close((td["visited"], td["action_mask"], td["done"], env.invalid),
                                           (seen, legal, seen.all(-1), invalid))
                expected = torch.where(legal.view(1000, batch, width).transpose(0, 1), 0., -torch.inf).half()
                for compress in (False, True):
                    saved = Map(legal, compress)
                    self.assertTrue(torch.equal(saved.unpack(saved.pack(legal)), legal))
                    bias = saved.unpack("bias")
                    self.assertEqual(saved.pack(bias), "bias")
                    self.assertEqual(bias.stride(), (1008000, 0, 1008, 1))
                    self.assertTrue(torch.equal(bias[:, 0], expected))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    unittest.main(verbosity=2)
