# rotary-metal

Rotary position embedding (RoPE) for Apple GPUs (PyTorch MPS), packaged for
[kernel-builder](https://github.com/huggingface/kernel-builder) / `kernels`.

- One launch rotates q and k; forward and backward; fp32 / fp16 / bf16 (mixed
  q/cos dtypes follow eager promotion).
- Math in fp32, one rounding to the output dtype.
- `torch.library` custom op (`pt2_compliant`): works under `torch.compile(fullgraph=True)`
  with no graph breaks, including dynamic shapes.
- Vectorized path for the usual layout (contiguous head dim, cos/sin shared over heads);
  any other layout (per-head cos, `unsqueeze_dim=2`, odd head dims, misaligned views)
  goes through a generic strided kernel.

## API

```python
from rotary_metal import apply_rotary_pos_emb, apply_rotary

q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)  # transformers signature
x = apply_rotary(x, cos, sin)  # rotates the first 2*cos.shape[-1] entries, passes the rest
```

`layers.apply_rotary_transformers` has the same name and signature as the layer in
`kernels-community/rotary`, so a transformers `rotary_pos_emb` mapping for `mps` can
point at it.

## Tests

`pytest tests` (111 tests) compares against transformers' eager `apply_rotary_pos_emb`
(and its fp32 / half-cos variants) with an fp64 reference: head_dim 32–128, partial
rotary, odd sequence lengths, batch > 1, GQA, single KV head, grads, double backward,
`opcheck`, fullgraph compile and `kernelize` on a Qwen3 model.
Passes on torch 2.10, 2.15 and 2.16 (dev build and kernel-builder builds).

## Numbers (Apple M4, torch 2.16)

Micro (`dev/bench_micro.py`): vs eager 2.4–5.9x forward, 2.8–6.3x fwd+bwd;
vs `torch.compile` 0.94–1.34x forward, 1.27–1.71x fwd+bwd. Large shapes run at copy bandwidth.

End to end (`dev/bench_e2e.py`, bf16, % time saved vs stock eager; "free" = rotary skipped):

| model | case | kernel | free |
|---|---|---|---|
| qwen3-0.6b | forward 1x1024 | 4.6% | 5.6% |
| qwen3-0.6b | train 2x512 | 2.2% | 2.7% |
| qwen3-0.6b | decode | 2.3% | 2.9% |
| llama-1b | forward 1x1024 | 1.4% | 1.5% |
| llama-1b | train 2x512 | 1.0% | 1.3% |
| llama-1b | decode | 0.8% | 0.8% |

With a compiled model there is no measurable gain (−0.1 to +0.2%): inductor already
fuses rotary well.

## Development

```
python dev/build_local.py          # dev build into build/
pytest tests
ROTARY_BACKEND=local pytest tests  # test an existing build/, e.g. from kernel-builder
```

License: Apache-2.0.
