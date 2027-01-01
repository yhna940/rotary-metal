# Profiling and bottlenecks

## How much can rotary give?

Before looking at the kernel, it helps to know the most any rotary kernel could save. To estimate that, the
benchmark also runs the model with rotary skipped: `q` and `k` go through unchanged.

| Time saved, eager bf16 | forward 1x1024 | train step 2x512 | decode |
|---|---|---|---|
| qwen3-0.6b, this kernel | 4.6% | 2.2% | 2.3% |
| qwen3-0.6b, rotary skipped | 5.6% | 2.7% | 2.9% |
| llama-1b, this kernel | 1.4% | 1.0% | 0.8% |
| llama-1b, rotary skipped | 1.5% | 1.3% | 0.8% |

The kernel gets 80 to 100% of this estimate, so a faster rotary would hardly change the model. Rotary is a small
part of these models to begin with: one call per layer, 28 in qwen3-0.6b and 16 in the llama-1b shape.

Qwen3 gains more because its head dim is 128, its model is smaller, and it has more layers, so rotary is a larger
share of the time. The llama shape has larger matrix multiplications.

## Where the time goes in the kernel

**Long inputs: memory.** For the qwen3 shape at 1x1024, the forward reads and writes 12.6 MB in 0.159 ms for
bf16 and 25 MB in 0.304 ms for fp32, about 80 GB/s in both cases. Halving the bytes halves the time, and a plain
copy of `q` and `k` takes about as long, so the kernel is limited by memory traffic.

**Decoding: launch cost.** With one token there are only a few thousand pairs to rotate. The kernel takes about
11 to 16 µs, which is close to the cost of launching any Metal kernel from PyTorch.

**Stock eager: many passes.** The stock function runs `rotate_half` (a slice and a concatenation), two
multiplications and an addition, for `q` and again for `k`. Each is its own pass over memory, which is why the
kernel is 4 to 6 times faster on long inputs.

## The bug that the empty-kernel test found

An early version had an alignment check that tested the stride of the last dim, which is always 1, for
divisibility by 4. Every call went through the generic kernel. It still passed every test and was already faster
than eager, so the numbers looked plausible. A timing run with the kernel body removed showed the same time as
the full kernel, and a printout of the grid showed the generic path. The tests now cover the vectorized path for
both widths and the generic path separately.
