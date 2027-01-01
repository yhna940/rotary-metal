# Version history

## v0

First version.

- One Metal launch rotates q and k, forward and backward, for fp32, fp16 and bf16
- `apply_rotary_pos_emb`, `apply_rotary` and `layers.apply_rotary_transformers`
- Partial rotary, GQA, any strides
- `torch.compile` support without graph breaks
