---
library_name: kernels
license: apache-2.0
tags:
  - kernel
  - metal
---

# rotary-metal

Rotary position embedding (RoPE) for Apple silicon (PyTorch MPS) with a backward pass and `torch.compile`
support, as a drop-in for transformers' `apply_rotary_pos_emb` (Llama, Qwen3, ...).

## How to use

```python
# pip install -U kernels
from kernels import get_kernel

# trust_remote_code: yhna is not a trusted kernel publisher on the Hub.
kernel = get_kernel("yhna/rotary-metal", version=0, trust_remote_code=True)

# q: (B, H, S, D), k: (B, Hk, S, D), cos/sin: (B, S, D) as transformers builds them
q, k = kernel.apply_rotary_pos_emb(q, k, cos, sin)
```

Builds are available for torch 2.10, 2.15 and 2.16, and need macOS 26 or later.

## Available functions

- `apply_rotary_pos_emb`
- `apply_rotary`

## Available layers

- `apply_rotary_transformers` (kernel mapping name `rotary_pos_emb`)

## Links

- [Documentation and benchmarks](https://yhna940.github.io/rotary-metal/)
- [Source](https://github.com/yhna940/rotary-metal)
