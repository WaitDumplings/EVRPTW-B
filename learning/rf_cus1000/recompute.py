"""Bound memory for full-start RF training by recomputing the pointer in backward."""
from contextlib import contextmanager
from unittest.mock import patch

import math
import torch
from .saved_mask import Map
from torch.utils.checkpoint import checkpoint
from rl4co.models.nn.env_embeddings.dynamic import StaticEmbedding
from rl4co.utils import decoding
from rl4co.utils.ops import unbatchify


class ChosenLogProbability(torch.autograd.Function):
    """Exactly one column per row. Its gradient has no repeated target indices."""
    @staticmethod
    def forward(ctx, logp, action):
        ctx.save_for_backward(action)
        ctx.width = logp.shape[1]
        return logp.gather(1, action[:, None]).squeeze(1)

    @staticmethod
    def backward(ctx, grad):
        action, = ctx.saved_tensors
        column = torch.arange(ctx.width, device=action.device)
        return torch.where(column[None, :] == action[:, None], grad[:, None], 0.), None


@contextmanager
def recompute_pointer(decoder):
    """Reuse attention heads and a single legal map per step. Never resample on backward.

    Only the training call in this single-threaded worker sees this specialization.
    Inference retains the installed RouteFinder / RL4CO implementation.
    """
    if decoder.is_dynamic_embedding or not isinstance(decoder.dynamic_embedding, StaticEmbedding):
        raise TypeError("Expected the RF static multistart decoder")
    pointer = decoder.pointer

    def query(td, cached, num_starts):
        if num_starts != 1000:
            raise ValueError("Expected the full set of 1000 starts")
        # The RF-TE context only uses seven fields. Avoid transforming the whole TensorDict.
        state = {k: unbatchify(td[k], num_starts) for k in (
            "current_node", "used_capacity_backhaul", "used_capacity_linehaul",
            "vehicle_capacity", "distance_limit", "current_route_length", "current_time")}
        if isinstance(cached.graph_context, torch.Tensor):
            raise ValueError("Unexpected graph context")
        q = decoder.context_embedding(cached.node_embeddings, state) + cached.graph_context
        # Each static key and value is identical at every step. Keep one copy.
        if not hasattr(cached, "_static_kvl"):
            cached._static_kvl = decoder._compute_kvl(cached, state)
        return (q, cached._static_kvl), td["action_mask"]

    class Sampling(decoding.Sampling):
        def step(self, inputs, mask, td=None, action=None, **kwargs):
            if action is not None or self.store_all_logp or self.improvement_method_mode or not self.mask_logits:
                raise ValueError("Expected native masked multistart sampling")
            q, kvl = inputs
            options = dict(temperature=self.temperature, top_p=self.top_p, top_k=self.top_k,
                           tanh_clipping=self.tanh_clipping, mask_logits=True)
            selected = []

            def score(heads, legal):
                projected = pointer.project_out(heads)
                point = torch.bmm(projected, kvl[2].transpose(-2, -1)) / math.sqrt(projected.size(-1))
                if torch.isnan(point).any():
                    raise AssertionError("Logits contain NaNs")
                logits = point.transpose(0, 1).flatten(0, 1)
                logp = decoding.process_logits(logits, legal, **options)
                if not selected:
                    with torch.no_grad():
                        probs = logp.exp()
                        sample = torch.multinomial(probs, 1)
                        while not legal.gather(1, sample).all():
                            sample = torch.multinomial(probs, 1)
                        selected.append(sample.squeeze(1))
                return ChosenLogProbability.apply(logp, selected[0])

            def attend(query, legal):
                attn_mask = legal.view(query.size(1), query.size(0), -1).transpose(0, 1)
                return pointer._inner_mha(query, kvl[0], kvl[1], attn_mask)

            allocated = torch.cuda.memory_allocated()
            if allocated >= 8820 * 2**20:
                # Retain the outer CPU spill hook for exceptionally long routes.
                def full_score(query, legal):
                    return score(attend(query, legal), legal)
                chosen = checkpoint(full_score, q, mask, use_reentrant=False, preserve_rng_state=False)
            else:
                storage = Map(mask, allocated > 5650 * 2**20)
                with torch.autograd.graph.saved_tensors_hooks(storage.pack, storage.unpack):
                    heads = attend(q, mask)
                    chosen = checkpoint(score, heads, mask, use_reentrant=False, preserve_rng_state=False)
            td.set("action", selected[0])
            self.actions.append(selected[0])
            self.logprobs.append(chosen)
            return td

    with patch.object(decoder, "forward", query), patch.object(decoding, "Sampling", Sampling):
        yield
