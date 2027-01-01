// Rotary position embedding (half-split layout, as in transformers' rotate_half) for a
// query and a key tensor in one launch:
//
//   out[d]     = x[d]     * cos[d] - x[d + R] * sin[d]      d < R
//   out[d + R] = x[d + R] * cos[d] + x[d]     * sin[d]
//   out[d]     = x[d]                                       2R <= d < D (partial rotary)
//
// computed in fp32 and rounded once. With `conj` the sign of sin flips, which is the
// backward pass. Tensors are 4D with any strides; cos and sin are broadcast by stride 0.
//
// Self-contained (no project headers), so it can also be compiled at runtime.

#include <metal_stdlib>
using namespace metal;

// Must match the structs in rotary_metal.mm.
struct Side {
  uint n1, n2;   // sizes of dims 1 and 2
  uint z;        // size of dim 0 times dim 1
  uint pad;
  long x[4], o[4], c[4], s[4];  // strides in elements: input, output, cos, sin
};

struct RotaryParams {
  uint D;        // last dim
  uint R;        // rotated pairs; dims [2R, D) pass through
  float sign;    // 1, or -1 for the backward
  uint pad;
  Side q, k;
};

template <typename I, typename C, typename O>
kernel void rotary(device const I *q [[buffer(0)]],
                   device const I *k [[buffer(1)]],
                   device const C *cos_ [[buffer(2)]],
                   device const C *sin_ [[buffer(3)]],
                   device O *oq [[buffer(4)]],
                   device O *ok [[buffer(5)]],
                   constant RotaryParams &p [[buffer(6)]],
                   uint3 gid [[thread_position_in_grid]]) {
  const uint j = gid.x;
  uint z = gid.z;
  const bool is_q = z < p.q.z;
  constant Side &sd = is_q ? p.q : p.k;
  if (!is_q) z -= p.q.z;
  if (gid.y >= sd.n2 || z >= sd.z) return;
  device const I *x = is_q ? q : k;
  device O *o = is_q ? oq : ok;
  const long i0 = z / sd.n1, i1 = z % sd.n1, i2 = gid.y;
  const long bx = i0 * sd.x[0] + i1 * sd.x[1] + i2 * sd.x[2];
  const long bo = i0 * sd.o[0] + i1 * sd.o[1] + i2 * sd.o[2];
  if (j < p.R) {
    const long bc = i0 * sd.c[0] + i1 * sd.c[1] + i2 * sd.c[2];
    const long bs = i0 * sd.s[0] + i1 * sd.s[1] + i2 * sd.s[2];
    const float a = float(x[bx + j * sd.x[3]]);
    const float b = float(x[bx + (j + p.R) * sd.x[3]]);
    const float c = float(cos_[bc + j * sd.c[3]]);
    const float s = p.sign * float(sin_[bs + j * sd.s[3]]);
    o[bo + j * sd.o[3]] = O(a * c - b * s);
    o[bo + (j + p.R) * sd.o[3]] = O(b * c + a * s);
  } else {
    const long d = j + p.R;  // j in [R, D - R) -> d in [2R, D)
    o[bo + d * sd.o[3]] = O(float(x[bx + d * sd.x[3]]));
  }
}

// Fast path for the common layout: last dim contiguous, everything aligned to W elements,
// 32-bit offsets, cos and sin shared by all heads. Each thread handles W pairs (or W
// pass-through entries) of one row. W is 8 when the sizes allow it, else 4.
struct FastParams {
  uint R, P;         // rotated pairs, pass-through entries
  uint xr, xt;       // threads per row for the rotated part, and in total
  uint hq, ht;       // q heads, q + k heads
  uint S;
  float sign;
  uint q[3], k[3], oq[3], ok[3], c[2], s[2];  // strides of dims 0..2 (cos, sin: 0 and 2)
};

template <typename T>
inline float4 load4(device const T *p) { return float4(*(device const vec<T, 4> *)p); }
template <typename T>
inline void store4(device T *p, float4 v) { *(device vec<T, 4> *)p = vec<T, 4>(v); }

template <typename I, typename C, typename O, uint W>
kernel void rotary_vec(device const I *q [[buffer(0)]],
                       device const I *k [[buffer(1)]],
                       device const C *cos_ [[buffer(2)]],
                       device const C *sin_ [[buffer(3)]],
                       device O *oq [[buffer(4)]],
                       device O *ok [[buffer(5)]],
                       constant FastParams &p [[buffer(6)]],
                       uint3 gid [[thread_position_in_grid]]) {
  const uint t = gid.x, pos = gid.y, b = gid.z / p.ht, h = gid.z % p.ht;
  if (t >= p.xt || pos >= p.S) return;
  const bool is_q = h < p.hq;
  const uint hh = is_q ? h : h - p.hq;
  device const I *x = is_q ? q + b * p.q[0] + hh * p.q[1] + pos * p.q[2]
                           : k + b * p.k[0] + hh * p.k[1] + pos * p.k[2];
  device O *o = is_q ? oq + b * p.oq[0] + hh * p.oq[1] + pos * p.oq[2]
                     : ok + b * p.ok[0] + hh * p.ok[1] + pos * p.ok[2];
  if (t < p.xr) {
    const uint j = W * t;
    device const C *cp = cos_ + b * p.c[0] + pos * p.c[1] + j;
    device const C *sp = sin_ + b * p.s[0] + pos * p.s[1] + j;
    float4 c[W / 4], s[W / 4];
    for (uint u = 0; u < W / 4; ++u) {
      c[u] = load4(cp + 4 * u);
      s[u] = p.sign * load4(sp + 4 * u);
    }
    float4 a[W / 4], bb[W / 4];
    for (uint u = 0; u < W / 4; ++u) {
      a[u] = load4(x + j + 4 * u);
      bb[u] = load4(x + p.R + j + 4 * u);
    }
    for (uint u = 0; u < W / 4; ++u) {
      store4(o + j + 4 * u, a[u] * c[u] - bb[u] * s[u]);
      store4(o + p.R + j + 4 * u, bb[u] * c[u] + a[u] * s[u]);
    }
  } else {
    const uint d = 2 * p.R + W * (t - p.xr);
    for (uint u = 0; u < W / 4; ++u) store4(o + d + 4 * u, load4(x + d + 4 * u));
  }
}

// Names are rotary_<input>_<cos>_<output> and rotary_vec<W>_<input>_<cos>_<output>.
#define INST(I, IN, C, CN, O, ON)                                                          \
  template [[host_name("rotary_" #IN "_" #CN "_" #ON)]] kernel void rotary<I, C, O>(      \
      device const I *, device const I *, device const C *, device const C *, device O *, \
      device O *, constant RotaryParams &, uint3);                                        \
  template [[host_name("rotary_vec4_" #IN "_" #CN "_" #ON)]] kernel void                  \
  rotary_vec<I, C, O, 4>(device const I *, device const I *, device const C *,            \
                         device const C *, device O *, device O *, constant FastParams &, \
                         uint3);                                                          \
  template [[host_name("rotary_vec8_" #IN "_" #CN "_" #ON)]] kernel void                  \
  rotary_vec<I, C, O, 8>(device const I *, device const I *, device const C *,            \
                         device const C *, device O *, device O *, constant FastParams &, \
                         uint3);
#define INST_O(I, IN, C, CN) \
  INST(I, IN, C, CN, float, f32) INST(I, IN, C, CN, half, f16) INST(I, IN, C, CN, bfloat, bf16)
#define INST_C(I, IN) \
  INST_O(I, IN, float, f32) INST_O(I, IN, half, f16) INST_O(I, IN, bfloat, bf16)
INST_C(float, f32)
INST_C(half, f16)
INST_C(bfloat, bf16)
