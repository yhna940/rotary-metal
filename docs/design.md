# Design

## Numerics

With `R = D / 2` and `a`, `b` the two halves of a head, the forward is the rotate-half RoPE of transformers:

```
out[:R]  = a * cos - b * sin
out[R:]  = b * cos + a * sin
```

The kernel reads `cos` and `sin` for the first half only, computes in fp32 and rounds once to the output dtype.
The stock bf16 function rounds after each of its operations (`q * cos`, `rotate_half(q) * sin`, the sum), so the
kernel's results are as close to fp64 as eager's or closer. The tests check exactly that: against an fp64
reference, the kernel's error may not exceed eager's by more than one ulp.

`torch.compile` also fuses the stock function into fp32 math with one rounding, so a compiled stock model and a
compiled model with this kernel give bit-identical logits.

The backward is the same rotation with the sign of `sin` flipped, so it uses the same kernel with `sign = -1`.
It needs nothing saved from the forward except `cos` and `sin`.

## One launch for q and k

`q` and `k` usually have different numbers of heads (grouped-query attention) and are strided views of the
projection output. The grid's third dimension covers the heads of `q` followed by the heads of `k`, so one
launch rotates both, with separate strides for each. In the backward the same launch computes `dq` and `dk`; a
gradient that is missing, because `q` or `k` did not need one, becomes an empty side with no threads.

## Two kernels

**Vectorized.** Taken for the common layout: the head dim is contiguous, `R` and the pass-through part are
multiples of 4, the start and the strides are aligned to 4 elements, and `cos` and `sin` are shared by all heads.
Each thread handles 4 or 8 consecutive pairs of one head (8 when the sizes allow), with vector loads and stores.
The grid is (pairs / width, sequence, batch x heads).

**Generic.** Everything else: any strides in all four dims, 64-bit offsets, `cos` and `sin` that differ per head
or are strided, and head dims such as 36. One thread per pair.

Both kernels copy the part of the head past `2R` unchanged, which gives partial rotary (`apply_rotary`).

Every combination of input, `cos` and output dtype is compiled, 27 per kernel, so mixed-dtype calls need no
conversions on the host.

## Output layout

Outputs are created with `empty_like(q)`, which keeps the strides of the input. A transposed `(B, H, S, D)` view
of a `(B, S, H, D)` buffer stays that way, so the attention code that follows sees the layout it would have seen
with the stock function.

## PyTorch integration

`rotary(q, k, cos, sin, conj, out_dtype)` is one registered operator with MPS, Meta and Autograd
implementations, tagged `pt2_compliant`. The Meta version is what lets `torch.compile` trace it without graph
breaks, including with dynamic shapes. Kernels are encoded on torch's current MPS stream, so they run in order
with the rest of the model and need no extra synchronization.

The backward calls the same operator, so double backward works too. Gradients for `cos` and `sin` are not
computed: rotary tables are constants in the models this targets.
