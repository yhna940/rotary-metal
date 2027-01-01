# Benchmarks

Measured on an M4 with 16 GB, macOS 27.2, transformers 5.27.1, kernels 0.19.3. Variants alternate within every
round and the tables show medians. The raw data is in
[`bench/`](https://github.com/yhna940/rotary-metal/tree/main/bench).

## End to end

Models with the real shapes and random weights, bf16, torch 2.16, 6 rounds. Savings are against the stock model in
the same round, with the lowest and highest round in brackets. "Rotary skipped" passes `q` and `k` through
unchanged, to show the most any rotary kernel could save.

### Eager

| Model | Case | Stock | This kernel | Time saved | Rotary skipped saves |
|---|---|---|---|---|---|
| qwen3-0.6b | forward 1x1024 | 382.3 ms | 364.7 ms | 4.6% (4.4 to 4.7) | 5.6% |
| qwen3-0.6b | train step 2x512 | 1639.1 ms | 1601.9 ms | 2.2% (1.8 to 2.6) | 2.7% |
| qwen3-0.6b | decode, per token | 15.4 ms | 15.0 ms | 2.3% (2.1 to 3.4) | 2.9% |
| llama-1b | forward 1x1024 | 633.0 ms | 624.5 ms | 1.4% (1.3 to 1.4) | 1.5% |
| llama-1b | train step 2x512 | 2552.3 ms | 2528.1 ms | 1.0% (0.9 to 1.1) | 1.3% |
| llama-1b | decode, per token | 24.9 ms | 24.7 ms | 0.8% (0.5 to 1.2) | 0.8% |

Outputs match the stock model up to bf16 rounding: largest logit difference 0.043 (qwen3) and 0.117 (llama),
loss 12.15049 against 12.15004 and 12.17958 against 12.17867.

### Whole model under torch.compile

| Model | Case | Stock | This kernel | Time saved |
|---|---|---|---|---|
| qwen3-0.6b | forward 1x1024 | 354.1 ms | 354.3 ms | -0.1% (-0.2 to 0.0) |
| qwen3-0.6b | train step 2x512 | 1430.0 ms | 1426.2 ms | 0.2% (0.1 to 0.4) |
| llama-1b | forward 1x1024 | 619.8 ms | 619.2 ms | 0.1% (-0.04 to 0.4) |
| llama-1b | train step 2x512 | 2424.7 ms | 2425.0 ms | -0.01% (-1.1 to 0.3) |

Logits and loss are bit-identical to the compiled stock model; see [Design](design.md#numerics).

## Micro benchmarks

One `apply_rotary_pos_emb` call on `q` and `k` in the layout attention layers pass in (transposed views of
`(B, S, H, D)`), against the stock transformers function and the same function under `torch.compile`. Times in
µs, median of 9 rounds, torch 2.16. "fwd+bwd" includes the backward for both `q` and `k`.

Shapes are `(B, S, H, Hk, D)`: qwen3-0.6b is `(.., .., 16, 8, 128)` and llama-1b is `(.., .., 32, 8, 64)`.

### bf16

| Model | Case | Pass | This kernel | Eager | Compiled | vs eager | vs compiled |
|---|---|---|---|---|---|---|---|
| qwen3 | decode | fwd | 16.3 | 38.8 | 15.5 | 2.38x | 0.95x |
| qwen3 | decode | fwd+bwd | 41.3 | 115.4 | 54.0 | 2.79x | 1.31x |
| qwen3 | decode b8 | fwd | 13.0 | 41.0 | 14.7 | 3.14x | 1.13x |
| qwen3 | decode b8 | fwd+bwd | 39.8 | 112.3 | 52.8 | 2.82x | 1.33x |
| qwen3 | 1x1024 | fwd | 158.5 | 772.3 | 165.0 | 4.87x | 1.04x |
| qwen3 | 1x1024 | fwd+bwd | 324.6 | 1648.3 | 433.3 | 5.08x | 1.33x |
| qwen3 | 2x512 | fwd | 160.0 | 772.3 | 163.4 | 4.83x | 1.02x |
| qwen3 | 2x512 | fwd+bwd | 319.8 | 1641.7 | 430.8 | 5.13x | 1.35x |
| qwen3 | 4x2048 | fwd | 1082.2 | 6302.0 | 1103.2 | 5.82x | 1.02x |
| qwen3 | 4x2048 | fwd+bwd | 2192.0 | 13843.7 | 3184.5 | 6.32x | 1.45x |
| llama | decode | fwd | 10.9 | 31.1 | 14.6 | 2.86x | 1.34x |
| llama | decode | fwd+bwd | 32.1 | 112.0 | 55.0 | 3.48x | 1.71x |
| llama | decode b8 | fwd | 11.2 | 32.7 | 15.1 | 2.91x | 1.34x |
| llama | decode b8 | fwd+bwd | 33.1 | 111.8 | 53.5 | 3.38x | 1.62x |
| llama | 1x1024 | fwd | 111.8 | 663.6 | 114.9 | 5.94x | 1.03x |
| llama | 1x1024 | fwd+bwd | 276.7 | 1413.0 | 365.1 | 5.11x | 1.32x |
| llama | 2x512 | fwd | 115.6 | 649.1 | 116.3 | 5.61x | 1.01x |
| llama | 2x512 | fwd+bwd | 279.6 | 1414.9 | 354.0 | 5.06x | 1.27x |
| llama | 4x2048 | fwd | 972.7 | 5261.7 | 917.3 | 5.41x | 0.94x |
| llama | 4x2048 | fwd+bwd | 1854.1 | 11542.4 | 2634.4 | 6.23x | 1.42x |

### fp32

| Model | Case | Pass | This kernel | Eager | Compiled | vs eager | vs compiled |
|---|---|---|---|---|---|---|---|
| qwen3 | decode | fwd | 11.0 | 31.1 | 14.7 | 2.83x | 1.34x |
| qwen3 | decode | fwd+bwd | 32.0 | 110.0 | 52.8 | 3.43x | 1.65x |
| qwen3 | 1x1024 | fwd | 303.8 | 1354.6 | 300.0 | 4.46x | 0.99x |
| qwen3 | 1x1024 | fwd+bwd | 581.0 | 3261.7 | 823.6 | 5.61x | 1.42x |
| qwen3 | 4x2048 | fwd | 2211.6 | 10493.2 | 2184.8 | 4.74x | 0.99x |
| qwen3 | 4x2048 | fwd+bwd | 4304.5 | 25623.1 | 6295.4 | 5.95x | 1.46x |
| llama | decode | fwd | 11.0 | 31.8 | 15.1 | 2.89x | 1.38x |
| llama | decode | fwd+bwd | 32.0 | 110.7 | 53.4 | 3.46x | 1.67x |
| llama | 1x1024 | fwd | 258.5 | 1128.0 | 245.6 | 4.36x | 0.95x |
| llama | 1x1024 | fwd+bwd | 489.0 | 2660.8 | 684.1 | 5.44x | 1.40x |
| llama | 4x2048 | fwd | 1864.1 | 8777.5 | 1777.4 | 4.71x | 0.95x |
| llama | 4x2048 | fwd+bwd | 3559.2 | 21286.1 | 5143.0 | 5.98x | 1.44x |

The other fp32 cases are in the raw data. Against compiled code the forward is at parity on long inputs
(0.94 to 1.04 times), because both run at memory speed.

### Other torch versions

The same 20 cases per pass on torch 2.15 and 2.10, with the release build for each. The first three columns are
the bf16 qwen3 1x1024 forward in µs; the ranges cover all cases.

| torch | This kernel | Eager | Compiled | vs eager, fwd | vs eager, fwd+bwd | vs compiled, fwd | vs compiled, fwd+bwd |
|---|---|---|---|---|---|---|---|
| 2.16 | 159 | 772 | 165 | 2.38 to 5.94x | 2.79 to 6.32x | 0.94 to 1.38x | 1.27 to 1.71x |
| 2.15 | 164 | 1035 | 171 | 2.53 to 8.14x | 3.08 to 7.07x | 0.94 to 1.33x | 1.24 to 1.76x |
| 2.10 | 148 | 2226 | 153 | 2.43 to 33.46x | 6.91 to 33.25x | 0.95 to 1.52x | 0.99 to 2.19x |

The kernel's own time barely changes between versions. Stock eager is slower on older torch, up to 33 times the
kernel's time on 2.10, so the gain there is larger than the end-to-end numbers above, which use 2.16.
On 2.10, compiled code comes close to the kernel for forward plus backward in several long-input cases (0.99 to
1.08 times); the kernel's lead over it there is mostly in decoding.
