#pragma once

#include <optional>
#include <tuple>

#include <torch/torch.h>

// Shared by the MPS and Meta kernels, so shape errors are the same on fake tensors.
void check_rotary(const at::Tensor &q, const at::Tensor &k, const at::Tensor &cos,
                  const at::Tensor &sin);
at::ScalarType rotary_out_dtype(const at::Tensor &q, const at::Tensor &cos,
                                std::optional<at::ScalarType> out_dtype);

std::tuple<at::Tensor, at::Tensor> rotary_mps(const at::Tensor &q, const at::Tensor &k,
                                              const at::Tensor &cos, const at::Tensor &sin,
                                              bool conj, std::optional<at::ScalarType> out_dtype);
