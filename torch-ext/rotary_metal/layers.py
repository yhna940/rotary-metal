import torch

from .functions import apply_rotary_pos_emb


class apply_rotary_transformers(torch.nn.Module):
    """Drop-in for transformers' `apply_rotary_pos_emb` (kernel mapping name `rotary_pos_emb`).

    Same name and signature as the layer of kernels-community/rotary.
    """

    can_torch_compile = True
    has_backward = True

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim)
