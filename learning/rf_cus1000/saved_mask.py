"""Save a single lossless CVRP eligibility map for SDPA bias and logit masking."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(p, dst, W: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    flags = tl.load(p + r * W + i, i < W, other=0).to(tl.int32)
    words = tl.sum(tl.reshape(flags << (i % 8), (BLOCK // 8, 8)), 1)
    tl.store(dst + r * (BLOCK // 8) + tl.arange(0, BLOCK // 8), words.to(tl.uint8))


@triton.jit
def _restore(p, dst, W: tl.constexpr, B: tl.constexpr, PAD: tl.constexpr,
             PACKED: tl.constexpr, BIAS: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    if PACKED:
        word = tl.load(p + r * (BLOCK // 8) + i // 8).to(tl.int32)
        flag = ((word >> (i % 8)) & 1) != 0
    else:
        flag = tl.load(p + r * W + i, i < W, other=0).to(tl.int1)
    if BIAS:
        # RL4CO queries [batch, heads, starts, nodes]; environment is start-major.
        row = r % B * 1000 + r // B
        tl.store(dst + row * PAD + i, tl.where(flag | (i >= W), 0.0, -float("inf")), i < PAD)
    else:
        tl.store(dst + r * W + i, flag, i < W)


class Map:
    def __init__(self, legal, compress):
        assert legal.dtype == torch.bool and legal.is_contiguous() and legal.size(1)==1001
        self.rows, self.width = legal.shape
        self.batch = self.rows // 1000
        self.compressed = compress
        self.data = legal
        if compress:
            self.data = torch.empty((self.rows, 128), dtype=torch.uint8, device=legal.device)
            _pack[(self.rows,)](legal, self.data, W=1001, BLOCK=1024)

    def pack(self, t):
        if t.ndim == 4 and t.shape[2:] == (1000, 1001):
            if t.dtype != torch.float16 or t.shape[:2] != (self.batch, 8) or t.stride() != (1008000, 0, 1008, 1):
                raise RuntimeError("Unsupported CVRP SDPA bias layout")
            return "bias"
        if t.dtype == torch.bool and t.shape == (self.rows, self.width):
            return "legal"
        return t.detach()

    def unpack(self, t):
        if isinstance(t, torch.Tensor):
            return t
        bias = t == "bias"
        if not bias and not self.compressed:
            return self.data
        x = torch.empty((self.rows, 1008 if bias else self.width), device=self.data.device,
                        dtype=torch.float16 if bias else torch.bool)
        _restore[(self.rows,)](self.data, x, W=1001, B=self.batch, PAD=1008,
                               PACKED=self.compressed, BIAS=bias, BLOCK=1024)
        if bias:
            return x.view(self.batch, 1, 1000, 1008)[:, :, :, :1001].expand(-1, 8, -1, -1)
        return x
