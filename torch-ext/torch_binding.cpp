#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>
#include <torch/torch.h>

#include "registration.h"
#include "torch_binding.h"

// One functional op with Meta and Autograd kernels in C++: eager calls carry no Python
// overhead, and torch.compile traces it like a built-in op. The backward of a rotation
// is the rotation by the negative angle, so the backward calls the same op.

using at::Tensor;

void check_rotary(const Tensor &q, const Tensor &k, const Tensor &cos, const Tensor &sin) {
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && cos.dim() == 4 && sin.dim() == 4,
              "rotary: q, k, cos and sin must be 4D");
  TORCH_CHECK(q.scalar_type() == k.scalar_type(), "rotary: q and k must have the same dtype");
  TORCH_CHECK(cos.scalar_type() == sin.scalar_type(), "rotary: cos and sin must have the same dtype");
  TORCH_SYM_CHECK(q.sym_size(3).sym_eq(k.sym_size(3)), "rotary: q and k must have the same last dim");
  for (int d = 0; d < 4; ++d)
    TORCH_SYM_CHECK(cos.sym_size(d).sym_eq(sin.sym_size(d)), "rotary: cos and sin must have the same shape");
  TORCH_SYM_CHECK((cos.sym_size(3) * 2).sym_le(q.sym_size(3)),
                  "rotary: cos and sin can cover at most half of the last dim");
}

at::ScalarType rotary_out_dtype(const Tensor &q, const Tensor &cos,
                                std::optional<at::ScalarType> out_dtype) {
  return out_dtype.value_or(at::promote_types(q.scalar_type(), cos.scalar_type()));
}

namespace {

using OutDtype = std::optional<at::ScalarType>;
using Sig = std::tuple<Tensor, Tensor>(const Tensor &, const Tensor &, const Tensor &,
                                       const Tensor &, bool, OutDtype);

std::tuple<Tensor, Tensor> call_rotary(const Tensor &q, const Tensor &k, const Tensor &cos,
                                       const Tensor &sin, bool conj, OutDtype out_dtype) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow(STRINGIFY(TORCH_EXTENSION_NAME) "::rotary", "")
                       .typed<Sig>();
  return op.call(q, k, cos, sin, conj, out_dtype);
}

std::tuple<Tensor, Tensor> rotary_meta(const Tensor &q, const Tensor &k, const Tensor &cos,
                                       const Tensor &sin, bool conj, OutDtype out_dtype) {
  check_rotary(q, k, cos, sin);
  const auto odt = rotary_out_dtype(q, cos, out_dtype);
  return {at::empty_like(q, q.options().dtype(odt)), at::empty_like(k, k.options().dtype(odt))};
}

struct RotaryFunction : public torch::autograd::Function<RotaryFunction> {
  static torch::autograd::variable_list forward(torch::autograd::AutogradContext *ctx,
                                                const Tensor &q, const Tensor &k,
                                                const Tensor &cos, const Tensor &sin, bool conj,
                                                OutDtype out_dtype) {
    at::AutoDispatchBelowADInplaceOrView guard;
    ctx->save_for_backward({cos, sin});
    ctx->saved_data["conj"] = conj;
    ctx->saved_data["dtype"] = static_cast<int64_t>(q.scalar_type());
    ctx->saved_data["D"] = q.size(3);
    auto [oq, ok] = call_rotary(q, k, cos, sin, conj, out_dtype);
    // Like eager: an output is differentiable only if its input requires grad.
    if (!q.requires_grad()) ctx->mark_non_differentiable({oq});
    if (!k.requires_grad()) ctx->mark_non_differentiable({ok});
    return {oq, ok};
  }

  static torch::autograd::variable_list backward(torch::autograd::AutogradContext *ctx,
                                                 torch::autograd::variable_list grads) {
    const bool dq = grads[0].defined(), dk = grads[1].defined();
    if (!dq && !dk) return {Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
    auto saved = ctx->get_saved_variables();
    const auto dtype = static_cast<at::ScalarType>(ctx->saved_data["dtype"].toInt());
    // A missing gradient becomes an empty side, which the kernel skips.
    const Tensor &ref = dq ? grads[0] : grads[1];
    const Tensor none = at::empty({0, 1, 1, ctx->saved_data["D"].toInt()}, ref.options());
    const Tensor gq = dq ? grads[0] : none, gk = dk ? grads[1] : none;
    // The grads have one dtype when both come from the same output dtype.
    auto [rq, rk] = call_rotary(gq, gk.to(gq.scalar_type()), saved[0], saved[1],
                                !ctx->saved_data["conj"].toBool(), dtype);
    return {dq ? rq : Tensor(), dk ? rk : Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
  }
};

std::tuple<Tensor, Tensor> rotary_autograd(const Tensor &q, const Tensor &k, const Tensor &cos,
                                           const Tensor &sin, bool conj, OutDtype out_dtype) {
  const bool grad = at::GradMode::is_enabled();
  TORCH_CHECK(!(grad && (cos.requires_grad() || sin.requires_grad())),
              "rotary: gradients with respect to cos and sin are not supported");
  TORCH_CHECK(!q._fw_grad(0).defined() && !k._fw_grad(0).defined(),
              "rotary: forward-mode AD is not supported");
  if (grad && (q.requires_grad() || k.requires_grad())) {
    auto out = RotaryFunction::apply(q, k, cos, sin, conj, out_dtype);
    return {out[0], out[1]};
  }
  at::AutoDispatchBelowADInplaceOrView guard;
  return call_rotary(q, k, cos, sin, conj, out_dtype);
}

}  // namespace

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "rotary(Tensor q, Tensor k, Tensor cos, Tensor sin, bool conj=False, "
      "ScalarType? out_dtype=None) -> (Tensor, Tensor)",
      {at::Tag::pt2_compliant_tag});
#if defined(METAL_KERNEL)
  ops.impl("rotary", torch::kMPS, &rotary_mps);
#endif
  ops.impl("rotary", torch::kMeta, &rotary_meta);
  ops.impl("rotary", torch::kAutograd, &rotary_autograd);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
