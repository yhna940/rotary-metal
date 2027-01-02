# rotary-metal

Rotary position embedding (RoPE) for Apple silicon (PyTorch MPS) with a backward pass and `torch.compile`
support, as a drop-in for transformers' `apply_rotary_pos_emb` (Llama, Qwen3, ...).

## Install and use

```bash
pip install torch kernels
```

```python
from kernels import get_kernel

# trust_remote_code: yhna is not a trusted kernel publisher on the Hub.
kernel = get_kernel("yhna/rotary-metal", version=0, trust_remote_code=True)

# q: (B, H, S, D), k: (B, Hk, S, D), cos/sin: (B, S, D) as transformers builds them
q, k = kernel.apply_rotary_pos_emb(q, k, cos, sin)
```

Needs macOS 26 or later. Use in a transformers model, and building from source:
**[yhna940.github.io/rotary-metal](https://yhna940.github.io/rotary-metal/)**

## Numbers

Time saved against the stock eager model (M4, torch 2.16, bf16):

| | forward 1x1024 | train step 2x512 | decode |
|---|---|---|---|
| qwen3-0.6b shape | 4.6% | 2.2% | 2.3% |
| llama-1b shape | 1.4% | 1.0% | 0.8% |

That is 80 to 100% of what skipping rotary altogether saves. The call itself is 2.4 to 6.3 times faster than
eager. With the whole model under `torch.compile` there is no gain.
[Why, and all other benchmarks](https://yhna940.github.io/rotary-metal/benchmarks/).

Part of a set of Mac kernels for models that transformers runs with CUDA-only kernels:
[gated-delta-metal](https://github.com/yhna940/gated-delta-metal),
[rmsnormgated-metal](https://github.com/yhna940/rmsnormgated-metal),
[causal-conv1d-metal](https://github.com/yhna940/causal-conv1d-metal),
[mamba2-scan-metal](https://github.com/yhna940/mamba2-scan-metal),
[selective-scan-metal](https://github.com/yhna940/selective-scan-metal),
[rmsnorm-metal](https://github.com/yhna940/rmsnorm-metal),
[flash-attn-metal](https://github.com/yhna940/flash-attn-metal).

## License

Apache-2.0
