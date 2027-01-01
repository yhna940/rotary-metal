// Metal (MPS) host side of the rotary kernel. Kernels are encoded on torch's current
// MPS stream, so they are ordered with the rest of the model's work.
// Manual reference counting (no ARC), like the other Hub Metal kernels.

#include <torch/torch.h>

#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSStream.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>

#include "torch_binding.h"

#if defined(EMBEDDED_METALLIB_HEADER)
#include EMBEDDED_METALLIB_HEADER  // kernel-builder: the compiled metallib
#elif defined(ROTARY_DEV_SOURCE)
#include "rotary_metal_source.h"  // dev/build_local.py: the shader source as a string
#endif

namespace {

// Must match the structs in rotary.metal.
struct Side {
  uint32_t n1, n2, z, pad;
  int64_t x[4], o[4], c[4], s[4];
};

struct RotaryParams {
  uint32_t D, R;
  float sign;
  uint32_t pad;
  Side q, k;
};

struct FastParams {
  uint32_t R, P, xr, xt, hq, ht, S;
  float sign;
  uint32_t q[3], k[3], oq[3], ok[3], c[2], s[2];
};

// Fills `f` and returns true if the fast kernel applies: last dims contiguous, strides and
// offsets multiples of 4, cos and sin shared by all heads, q and k with the same batch and
// sequence sizes, and all offsets within 32 bits.
// Returns the vector width W (8 or 4), or 0 for the generic kernel.
int fast_params(const at::Tensor &q, const at::Tensor &k, const at::Tensor &oq,
                const at::Tensor &ok, const at::Tensor &cos, const at::Tensor &sin, int64_t R,
                FastParams &f) {
  const int64_t D = q.size(3), P = D - 2 * R;
  if (R % 4 || P % 4 || q.numel() == 0) return 0;
  const int W = R % 8 == 0 && P % 8 == 0 ? 8 : 4;
  const bool has_k = k.numel() > 0;
  if (has_k && (k.size(0) != q.size(0) || k.size(2) != q.size(2))) return 0;
  // Vector loads need 4-element alignment; W = 8 is two of them.
  auto ok_tensor = [](const at::Tensor &t) {
    if (t.stride(3) != 1 || t.storage_offset() % 4) return false;
    int64_t span = 1;
    for (int d = 0; d < 4; ++d) {
      if (d < 3 && t.size(d) > 1 && t.stride(d) % 4) return false;
      span += (t.size(d) - 1) * t.stride(d);
    }
    return span + 4 < (int64_t(1) << 31);
  };
  for (const at::Tensor *t : {&q, &oq}) if (!ok_tensor(*t)) return 0;
  if (has_k) for (const at::Tensor *t : {&k, &ok}) if (!ok_tensor(*t)) return 0;
  const std::vector<int64_t> shape = {q.size(0), 1, q.size(2), R};
  for (const at::Tensor *t : {&cos, &sin}) {
    if (t->size(1) != 1) return 0;
    if (!ok_tensor(t->expand(shape))) return 0;
  }
  const at::Tensor c = cos.expand(shape), s = sin.expand(shape);
  f.R = R; f.P = P; f.xr = R / W; f.xt = R / W + P / W; f.S = q.size(2);
  f.hq = q.size(1); f.ht = q.size(1) + (has_k ? k.size(1) : 0);
  if (int64_t(q.size(0)) * f.ht > UINT32_MAX) return 0;
  for (int d = 0; d < 3; ++d) {
    f.q[d] = q.stride(d); f.oq[d] = oq.stride(d);
    f.k[d] = has_k ? k.stride(d) : 0; f.ok[d] = has_k ? ok.stride(d) : 0;
  }
  f.c[0] = c.stride(0); f.c[1] = c.stride(2); f.s[0] = s.stride(0); f.s[1] = s.stride(2);
  return W;
}

id<MTLLibrary> library() {
  static id<MTLLibrary> lib = nil;
  static std::once_flag once;
  static std::string message;
  std::call_once(once, [] {
    id<MTLDevice> device = at::mps::MPSDevice::getInstance()->device();
    NSError *error = nil;
#if defined(EMBEDDED_METALLIB_HEADER)
    lib = EMBEDDED_METALLIB_NAMESPACE::createLibrary(device, &error);
#elif defined(ROTARY_DEV_SOURCE)
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;  // bfloat
    opts.mathMode = MTLMathModeSafe;
    lib = [device newLibraryWithSource:[NSString stringWithUTF8String:rotary_metal_source]
                               options:opts
                                 error:&error];
    [opts release];
#endif
    if (lib == nil && error != nil) message = error.localizedDescription.UTF8String;
  });
  TORCH_CHECK(lib != nil, "rotary: could not load the Metal library: ", message);
  return lib;
}

id<MTLComputePipelineState> pipeline(const std::string &name) {
  static std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;
  id<MTLFunction> fn =
      [library() newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
  TORCH_CHECK(fn != nil, "rotary: no Metal function ", name);
  NSError *error = nil;
  id<MTLComputePipelineState> pso =
      [at::mps::MPSDevice::getInstance()->device() newComputePipelineStateWithFunction:fn
                                                                                 error:&error];
  [fn release];
  TORCH_CHECK(pso != nil, "rotary: pipeline ", name, " failed: ",
              error ? error.localizedDescription.UTF8String : "");
  cache[name] = pso;
  return pso;
}

const char *tag(at::ScalarType t) {
  switch (t) {
    case at::kFloat: return "f32";
    case at::kHalf: return "f16";
    case at::kBFloat16: return "bf16";
    default: TORCH_CHECK(false, "rotary: unsupported dtype ", t);
  }
  return "";
}

// Not called `bind`: ADL could then pick std::bind and silently bind nothing.
void set_tensor(id<MTLComputeCommandEncoder> enc, const at::Tensor &t, NSUInteger index) {
  [enc setBuffer:__builtin_bit_cast(id<MTLBuffer>, t.storage().data())
          offset:t.storage_offset() * t.element_size()
         atIndex:index];
}

// Fills one side; cos and sin are broadcast to x's leading dims by stride 0.
Side make_side(const at::Tensor &x, const at::Tensor &out, const at::Tensor &cos,
               const at::Tensor &sin, int64_t R) {
  Side s{};
  if (x.numel() == 0) return s;
  TORCH_CHECK(x.size(0) * x.size(1) <= UINT32_MAX && x.size(2) <= UINT32_MAX, "rotary: input too large");
  s.n1 = static_cast<uint32_t>(x.size(1));
  s.n2 = static_cast<uint32_t>(x.size(2));
  s.z = static_cast<uint32_t>(x.size(0) * x.size(1));
  const std::vector<int64_t> shape = {x.size(0), x.size(1), x.size(2), R};
  const at::Tensor c = cos.expand(shape), si = sin.expand(shape);
  for (int d = 0; d < 4; ++d) {
    s.x[d] = x.stride(d);
    s.o[d] = out.stride(d);
    s.c[d] = c.stride(d);
    s.s[d] = si.stride(d);
  }
  return s;
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> rotary_mps(const at::Tensor &q, const at::Tensor &k,
                                              const at::Tensor &cos, const at::Tensor &sin,
                                              bool conj, std::optional<at::ScalarType> out_dtype) {
  check_rotary(q, k, cos, sin);
  TORCH_CHECK(q.device().is_mps() && k.device().is_mps() && cos.device().is_mps() &&
                  sin.device().is_mps(),
              "rotary: all inputs must be on mps");
  const at::ScalarType odt = rotary_out_dtype(q, cos, out_dtype);
  at::Tensor oq = at::empty_like(q, q.options().dtype(odt));
  at::Tensor ok = at::empty_like(k, k.options().dtype(odt));
  const int64_t D = q.size(3), R = cos.size(3);
  RotaryParams p{};
  p.D = static_cast<uint32_t>(D);
  p.R = static_cast<uint32_t>(R);
  p.sign = conj ? -1.0f : 1.0f;
  FastParams f{};
  const int W = fast_params(q, k, oq, ok, cos, sin, R, f);
  const bool fast = W > 0;
  f.sign = p.sign;
  if (!fast) {
    p.q = make_side(q, oq, cos, sin, R);
    p.k = make_side(k, ok, cos, sin, R);
  } else {
    p.q.z = f.hq * q.size(0);  // only for the early exit below
    p.q.n2 = f.S;
  }
  const uint64_t zs = uint64_t(p.q.z) + p.k.z;
  const uint32_t rows = std::max(p.q.z ? p.q.n2 : 0u, p.k.z ? p.k.n2 : 0u);
  if (zs == 0 || rows == 0 || D - R == 0) return {oq, ok};

  id<MTLComputePipelineState> pso = pipeline(std::string(fast ? (W == 8 ? "rotary_vec8_" : "rotary_vec4_") : "rotary_") +
                                             tag(q.scalar_type()) + "_" + tag(cos.scalar_type()) +
                                             "_" + tag(odt));
  const NSUInteger width = fast ? f.xt : static_cast<NSUInteger>(D - R);
  const NSUInteger depth = fast ? NSUInteger(q.size(0)) * f.ht : NSUInteger(zs);
  const NSUInteger maxt = pso.maxTotalThreadsPerThreadgroup;
  const NSUInteger tx = std::min<NSUInteger>(width, 64);
  const NSUInteger ty = std::max<NSUInteger>(1, std::min<NSUInteger>(rows, maxt / tx / 4));
  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  // An empty side is never read, so any buffer can stand in for it.
  const at::Tensor &kin = k.numel() ? k : q, &kout = k.numel() ? ok : oq;
  const at::Tensor &qin = q.numel() ? q : k, &qout = q.numel() ? oq : ok;
  dispatch_sync(stream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      set_tensor(enc, qin, 0);
      set_tensor(enc, kin, 1);
      set_tensor(enc, cos, 2);
      set_tensor(enc, sin, 3);
      set_tensor(enc, qout, 4);
      set_tensor(enc, kout, 5);
      if (fast) [enc setBytes:&f length:sizeof(f) atIndex:6];
      else [enc setBytes:&p length:sizeof(p) atIndex:6];
      [enc dispatchThreads:MTLSizeMake(width, rows, depth) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
    }
  });
  return {oq, ok};
}
