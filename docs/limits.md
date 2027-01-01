# Limits

## No gain under torch.compile

With the whole model compiled, the difference is between -0.1% and 0.2%. The kernel does run: the compiled
graph contains one `rotary` call per layer.

`torch.compile` already fuses the stock rotary function into a single shader with fp32 math, which is about as
fast as this kernel in the forward pass (0.94 to 1.04 times on long inputs). The kernel is 1.3 to 1.7 times faster
than compiled code for forward plus backward, but rotary is too small a part of the model for that to show.

If you compile the whole model, you do not need this kernel.

## The gain is small in eager mode too

Rotary takes 1 to 6% of the time of the models measured, so even a free rotary would save only that much. See
[Profiling](profiling.md).

## Slower path for some layouts

The vectorized kernel needs `cos` and `sin` shared by all heads and broadcast over dim 1. These take the generic
kernel, which is correct but slower:

- `unsqueeze_dim=2`, where `q` and `k` are `(B, S, H, D)`
- `cos` and `sin` that differ per head, or that are not contiguous in the last dim
- A rotated part or pass-through part that is not a multiple of 4 elements, such as head dim 36
- Inputs whose start or strides are not aligned to 4 elements

The models in transformers that use `apply_rotary_pos_emb` with the default `unsqueeze_dim=1` take the
vectorized path.

## Needs trust_remote_code

`kernels` loads without extra flags only from publishers that the Hub marks as trusted, such as
`kernels-community`. This repository is not one, so pass `trust_remote_code=True`, or a list with its name.

## Only one machine measured

All tests and benchmarks ran on a single M4 with 16 GB.

## End-to-end numbers

The models have the real shapes but random weights, and they were measured with torch 2.16 only. fp16 is tested
for correctness but not benchmarked.

## Not supported

- Gradients for `cos` and `sin`, which raise an error
- Forward-mode AD, `vmap` and the `torch.func` transforms
- The interleaved (GPT-J) layout, which no `apply_rotary_pos_emb` in transformers uses
- Devices other than `mps`
