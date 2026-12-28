#pragma once

#include "numi/tensor.hpp"
#include "numi/transformer.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace numi {

// Index of the largest logit (first maximum wins ties). The logits tensor
// is read in storage order. Throws std::invalid_argument if it is empty.
[[nodiscard]] std::size_t greedy_token(const Tensor& logits);

struct SamplingOptions {
    float temperature = 1.0F;
    std::size_t top_k = 0; // 0 keeps every token
    float top_p = 1.0F;    // 1 keeps every token
    std::uint64_t seed = 0;
};

// Samples one token from logits with temperature scaling and optional
// top-k / nucleus (top-p) truncation. Deterministic for a given seed.
// Throws std::invalid_argument on empty logits, a non-finite or
// non-positive temperature, top_p outside (0, 1], or top_k beyond the
// vocabulary size.
[[nodiscard]] std::size_t sample_token(const Tensor& logits, const SamplingOptions& options);

// Greedy autoregressive generation: repeatedly runs the full forward pass
// (no KV cache reuse here) and appends the argmax token, stopping early
// when eos_token_id is produced. Returns only the generated ids.
[[nodiscard]] std::vector<std::size_t> greedy_generate(const Transformer& model,
                                                       std::vector<std::size_t> prompt,
                                                       std::size_t max_new_tokens,
                                                       std::optional<std::size_t> eos_token_id);

} // namespace numi
