"""Training-only numerical variant of RADAR RRNCO's published RRNetDecoder.forward."""
import math

import torch
from einops import rearrange
from rl4co.utils.ops import gather_by_index, unbatchify


def stable_forward(self, td, cached, num_starts=0):
    """Keep the author's forward path and evaluate log(exp(x)+eps) in log space."""
    dynamic_multistart = self.is_dynamic_embedding and num_starts > 1
    if dynamic_multistart:
        cached = cached.batchify(num_starts=num_starts)
    elif num_starts > 1:
        td = unbatchify(td, num_starts)
    query = self._compute_q(cached, td)
    key, value, logit_key = self._compute_kvl(cached, td)
    mask = td["action_mask"]
    logits = self.pointer(query, key, value, logit_key, mask)
    outgoing_distance = gather_by_index(td["distance_matrix"], td["current_node"], dim=-2)
    bias = self.alpha * outgoing_distance
    if self.env_name == "rcvrptw":
        outgoing_time = gather_by_index(td["duration_matrix"], td["current_node"], dim=-2)
        bias = bias + self.beta * outgoing_time
    x = logits.float() - bias.float()
    logits = torch.logaddexp(x, x.new_tensor(math.log(1e-6)))
    if self.audit_stability:
        with torch.no_grad():
            native = (x.exp() + 1e-6).log()
            finite = torch.isfinite(native)
            ref = torch.logaddexp(x.double(), x.new_tensor(math.log(1e-6), dtype=torch.float64))
            stats = self.stability_stats
            stats["values"] += x.numel()
            stats["native_nonfinite"] += int((~finite).sum())
            stats["stable_nonfinite"] += int((~torch.isfinite(logits)).sum())
            stats["largest_actual_logit_minus_bias"] = max(stats["largest_actual_logit_minus_bias"], float(x.max()))
            stats["max_abs_vs_fp64"] = max(stats["max_abs_vs_fp64"],float((logits-ref).abs().max()))
            if finite.any():
                stats["max_abs_vs_finite_native"] = max(stats["max_abs_vs_finite_native"],float((logits[finite]-native[finite]).abs().max()))
    if num_starts > 1 and not dynamic_multistart:
        logits = rearrange(logits, "b s l -> (s b) l", s=num_starts)
        mask = rearrange(mask, "b s l -> (s b) l", s=num_starts)
    return logits, mask
