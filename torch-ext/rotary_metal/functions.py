import torch

from ._ops import ops


def _to4d(t: torch.Tensor) -> torch.Tensor:
    while t.dim() < 4:
        t = t.unsqueeze(0)
    return t


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """transformers' `apply_rotary_pos_emb`: rotate-half RoPE on 4D `q` and `k` of any layout.

    `cos` and `sin` have the last dim of `q` (two equal halves, as transformers builds them) or
    half of it. The math is in fp32; outputs have the dtype of `q * cos`. Differentiable in `q`
    and `k`; works under `torch.compile`.
    """
    half = q.shape[-1] // 2
    cos = cos.unsqueeze(unsqueeze_dim)[..., :half]
    sin = sin.unsqueeze(unsqueeze_dim)[..., :half]
    return ops.rotary(q, k, cos, sin)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE on one tensor of up to 4 dims, with partial rotary.

    `cos` and `sin` have `R` entries in the last dim and broadcast against the leading dims
    of `x`. The first `2 * R` entries of the last dim of `x` are rotated; the rest pass through.
    """
    if x.dim() > 4:
        raise ValueError("apply_rotary: at most 4 dims")
    x4, cos4, sin4 = _to4d(x), _to4d(cos), _to4d(sin)
    return ops.rotary(x4, x4.narrow(0, 0, 0), cos4, sin4)[0].reshape(x.shape)
