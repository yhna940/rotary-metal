# rotary-metal

Rotary position embedding (RoPE) for Apple silicon, running on PyTorch's MPS stream. It replaces
`apply_rotary_pos_emb` in transformers models (Llama, Qwen3, ...) and gives the same results up to rounding.

- One Metal launch rotates both `q` and `k`, forward and backward, so it works for training
- fp32, fp16 and bf16, with fp32 math inside and a single rounding at the end
- Grouped-query attention, partial rotary and any strides, including the transposed views that attention
  layers pass in
- Works under `torch.compile(fullgraph=True)` without graph breaks

In eager mode it saves 1 to 4.6% of a forward pass or training step on the two models measured, which is 80 to
100% of what removing rotary altogether would save. Under `torch.compile` it saves nothing: see
[Limits](limits.md).

## The Mac kernel set

Each of these replaces one CUDA-only kernel that transformers loads from the Hub, or a layer it runs as PyTorch ops:

| Kernel | Replaces | Models |
|---|---|---|
| [rotary-metal](https://yhna940.github.io/rotary-metal/) | rotary embedding | Llama, Qwen3, ... |
| [gated-delta-metal](https://yhna940.github.io/gated-delta-metal/) | fla `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule` | Qwen3.5, Qwen3-Next |
| [rmsnormgated-metal](https://yhna940.github.io/rmsnormgated-metal/) | fla `FusedRMSNormGated`, Mamba2's gated norm | Qwen3.5, Qwen3-Next, Mamba2 |
| [causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/) | `causal_conv1d_fn`, `causal_conv1d_update` | Mamba, Mamba2, Qwen3.5 |
| [mamba2-scan-metal](https://yhna940.github.io/mamba2-scan-metal/) | mamba_ssm `mamba_chunk_scan_combined`, `selective_state_update` | Mamba2 |
| [selective-scan-metal](https://yhna940.github.io/selective-scan-metal/) | mamba_ssm `selective_scan_fn`, `mamba_inner_fn` | Mamba |
| [rmsnorm-metal](https://yhna940.github.io/rmsnorm-metal/) | RMSNorm layers | Llama, Qwen3, ... |
| [flash-attn-metal](https://yhna940.github.io/flash-attn-metal/) | flash-attn `flash_attn_func`, `flash_attn_varlen_func` (training) | Llama, Qwen3, Mistral, ... |

## Install

```bash
pip install torch kernels
```

See the [support matrix](support.md) for the macOS and torch versions.

## Call the function

```python
import torch
from kernels import get_kernel

kernel = get_kernel("yhna/rotary-metal", version=0, trust_remote_code=True)

B, S, H, Hk, D = 1, 1024, 16, 8, 128
q = torch.randn(B, H, S, D, device="mps", dtype=torch.bfloat16)
k = torch.randn(B, Hk, S, D, device="mps", dtype=torch.bfloat16)

# cos and sin as transformers builds them: (B, S, D), two equal halves.
pos = torch.arange(S, device="mps")
freqs = torch.outer(pos, 1e6 ** (-torch.arange(0, D, 2, device="mps") / D))
emb = torch.cat((freqs, freqs), dim=-1)[None]
cos, sin = emb.cos().bfloat16(), emb.sin().bfloat16()

q, k = kernel.apply_rotary_pos_emb(q, k, cos, sin)
```

`trust_remote_code=True` is needed because `yhna` is not a trusted kernel publisher on the Hub.

## Use it in a transformers model

transformers marks its `apply_rotary_pos_emb` functions as kernel-replaceable under the name `rotary_pos_emb`.
The layer here has the same name and signature as the one in `kernels-community/rotary` that transformers uses
on CUDA:

```python
from kernels import LayerRepository, Mode, kernelize, use_kernel_mapping

repo = LayerRepository(
    "yhna/rotary-metal", layer_name="apply_rotary_transformers", version=0, trust_remote_code=True
)
with use_kernel_mapping({"rotary_pos_emb": {"mps": {Mode.INFERENCE: repo}}}):
    model = kernelize(model, mode=Mode.INFERENCE, device="mps")
```

For training, use `Mode.TRAINING` in both places and call `model.train()` first.

## API

| Name | Description |
|---|---|
| `apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)` | transformers' function: rotate-half RoPE on 4D `q` and `k`. `cos` and `sin` have the head dim of `q` (two equal halves) or half of it. Differentiable in `q` and `k`. |
| `apply_rotary(x, cos, sin)` | One tensor of up to 4 dims. `cos` and `sin` have `R` entries; the first `2R` entries of the last dim of `x` are rotated and the rest pass through. |
| `layers.apply_rotary_transformers` | Layer for `kernelize`, with the same `forward` as `apply_rotary_pos_emb`. |

The outputs have the promoted dtype of `q` and `cos`, like the transformers function.

## Build from source

```bash
pip install torch kernels transformers pytest ninja
python dev/build_local.py              # without Nix, into ./build
python -m pytest -q tests
python dev/bench_micro.py
python dev/bench_e2e.py qwen3-0.6b     # add --compile for torch.compile
```

Release builds come from `kernel-builder build --variant torch216-metal-aarch64-darwin .`, and
`ROTARY_BACKEND=local python -m pytest tests` tests an existing `./build`.
