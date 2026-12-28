"""Fused, per-trajectory CVRP mask on the original float64 quantities."""
import torch
import triton
import triton.language as tl


@triton.jit
def _visit(visited, dest, row_id, used, demands, threshold, action_mask, done, invalid,
           WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    n = tl.arange(0, BLOCK)
    inside = n < WIDTH
    offset = r * WIDTH + n
    target = tl.load(dest + r)
    idx = tl.load(row_id + r)
    seen = tl.load(visited + offset, mask=inside, other=1).to(tl.int1) | (n == target)
    tl.store(visited + offset, seen, mask=inside)
    load = tl.load(used + r)
    cap = tl.load(threshold + idx)
    demand = tl.load(demands + idx * WIDTH + n, mask=inside, other=0.)
    legal = inside & (~seen) & (n != 0) & (load + demand <= cap)
    can_serve = tl.max(legal.to(tl.int32), axis=0) != 0
    unserved = tl.max((inside & (~seen) & (n != 0)).to(tl.int32), axis=0) != 0
    pending = tl.max((inside & (~seen)).to(tl.int32), axis=0) != 0
    at_depot = target == 0
    tl.store(action_mask + offset, tl.where(n == 0, (~at_depot) | (~can_serve), legal), mask=inside)
    tl.store(done + r, ~pending)
    tl.store(invalid + r, 1, mask=at_depot & (~can_serve) & unserved)


def visit(env, td, idx, dest):
    visited = td["visited"]
    rows, width = visited.shape
    if env.invalid is None:
        if (width != 1001 or visited.dtype != torch.bool or
                env.demands.dtype != torch.float64 or td["used_cm3"].dtype != torch.float64):
            raise ValueError("Expected a bool visit mask and double-precision CVRP quantities")
        env.invalid = torch.zeros(rows, device=visited.device, dtype=torch.bool)
    assert all(x.is_contiguous() for x in (visited, idx, dest, td["used_cm3"], env.demands))
    mask = torch.empty_like(visited)
    done = torch.empty(rows, dtype=torch.bool, device=visited.device)
    _visit[(rows,)](visited, dest, idx, td["used_cm3"], env.demands, env.capacity_threshold,
                     mask, done, env.invalid, WIDTH=width, BLOCK=1024, num_warps=4)
    td["action_mask"] = mask
    td["done"] = done
