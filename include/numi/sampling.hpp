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
// top-k / nucleus (top-p) truncation; when both are set, both apply.
// Deterministic for a given seed.
// Throws std::invalid_argument on empty logits, a non-finite or
// non-positive temperature, top_p outside (0, 1], or top_k beyond the
// vocabulary size.
[[nodiscard]] std::size_t sample_token(const Tensor& logits, const SamplingOptions& options);

// Greedy autoregressive generation with KV-cache reuse: the prompt is
// prefilled once, then each generated token is decoded incrementally.
// Stops early when eos_token_id is produced, and stops (returning the
// tokens generated so far) when the context is full. Returns only the
// generated ids. Throws std::invalid_argument on an empty prompt.
[[nodiscard]] std::vector<std::size_t> greedy_generate(const Transformer& model,
                                                       std::vector<std::size_t> prompt,
                                                       std::size_t max_new_tokens,
                                                       std::optional<std::size_t> eos_token_id);

// Sampled autoregressive generation with KV-cache reuse: the prompt is
// prefilled once, then each generated token is decoded incrementally using
// sample_token. Stops early when eos_token_id is produced, and stops when
// the context is full. Returns only the generated ids. Deterministic for a
// given seed. Throws std::invalid_argument on an empty prompt or invalid
// sampling options.
[[nodiscard]] std::vector<std::size_t> generate(const Transformer& model,
                                                std::vector<std::size_t> prompt,
                                                std::size_t max_new_tokens,
                                                std::optional<std::size_t> eos_token_id,
                                                const SamplingOptions& sampling);

} // namespace numi
