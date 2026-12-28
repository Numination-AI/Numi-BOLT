#pragma once

#include "numi/rope.hpp"
#include "numi/tensor.hpp"

#include <cstddef>
#include <optional>

namespace numi {

struct RopeConfig {
    double theta = 10000.0;
    RopePairing pairing = RopePairing::interleaved;
};

struct AttentionOptions {
    bool causal = true;
    // Absolute sequence position of the first query / key row. The defaults
    // describe a full-sequence pass; incremental decoding passes the current
    // position as query_position_offset with keys starting at 0.
    std::size_t query_position_offset = 0;
    std::size_t key_position_offset = 0;
    std::optional<RopeConfig> rope;
};

// Scaled dot-product attention over the last dimension split into heads:
// q is [rows, num_query_heads * head_dim], k and v are
// [rows, num_key_value_heads * head_dim] with identical shapes. Query head h
// attends to key/value head h / (num_query_heads / num_key_value_heads), so
// grouped-query and multi-head attention are the same code path. Scores are
// scaled by 1/sqrt(head_dim); with causal=true, keys after the query
// position are masked out before a numerically stable softmax.
// Throws std::invalid_argument on rank/shape mismatches, a zero head_dim,
// widths not divisible by head_dim, or a query/KV head count that does not
// divide evenly.
[[nodiscard]] Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v,
                               std::size_t head_dim, const AttentionOptions& options = {});

} // namespace numi
