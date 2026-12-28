#include "numi/attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace numi {
namespace {

// Copies head `head` (columns [head*head_dim, (head+1)*head_dim)) of a
// rank-2 tensor into a [rows, head_dim] tensor.
Tensor slice_head(const Tensor& x, std::size_t head, std::size_t head_dim) {
    const std::size_t rows = x.shape()[0];
    std::vector<float> values(rows * head_dim);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t col = 0; col < head_dim; ++col)
            values[row * head_dim + col] = x.values()[row * x.shape()[1] + head * head_dim + col];
    return Tensor({rows, head_dim}, std::move(values));
}

void write_head(const Tensor& slice, std::size_t head, std::size_t head_dim, std::vector<float>& out,
                std::size_t out_width) {
    const std::size_t rows = slice.shape()[0];
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t col = 0; col < head_dim; ++col)
            out[row * out_width + head * head_dim + col] = slice.values()[row * head_dim + col];
}

} // namespace

Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, std::size_t head_dim,
                 const AttentionOptions& options) {
    if (q.rank() != 2 || k.rank() != 2 || v.rank() != 2)
        throw std::invalid_argument("attention requires rank-2 tensors");
    if (k.shape() != v.shape())
        throw std::invalid_argument("attention keys and values must have identical shapes");
    if (head_dim == 0) throw std::invalid_argument("attention head dimension must be non-zero");
    const std::size_t q_rows = q.shape()[0];
    const std::size_t q_width = q.shape()[1];
    const std::size_t kv_width = k.shape()[1];
    if (q_width % head_dim != 0 || kv_width % head_dim != 0)
        throw std::invalid_argument("attention widths must be multiples of the head dimension");
    const std::size_t q_heads = q_width / head_dim;
    const std::size_t kv_heads = kv_width / head_dim;
    if (kv_heads == 0 || q_heads % kv_heads != 0)
        throw std::invalid_argument("query head count must be a multiple of the key/value head count");
    const std::size_t group = q_heads / kv_heads;
    const std::size_t kv_rows = k.shape()[0];
    if (options.query_position_offset > std::numeric_limits<std::size_t>::max() - q_rows ||
        options.key_position_offset > std::numeric_limits<std::size_t>::max() - kv_rows)
        throw std::invalid_argument("attention position offset overflow");

    std::optional<Tensor> q_rotated_storage;
    std::optional<Tensor> k_rotated_storage;
    const Tensor* q_rotated = &q;
    const Tensor* k_rotated = &k;
    if (options.rope.has_value()) {
        const RopeConfig& rope = *options.rope;
        std::vector<float> q_values = q.values();
        for (std::size_t head = 0; head < q_heads; ++head) {
            const Tensor rotated = apply_rope(slice_head(q, head, head_dim), q_rows,
                                              options.query_position_offset, rope.theta, rope.pairing);
            write_head(rotated, head, head_dim, q_values, q_width);
        }
        q_rotated_storage = Tensor(q.shape(), std::move(q_values));
        q_rotated = &*q_rotated_storage;
        std::vector<float> k_values = k.values();
        for (std::size_t head = 0; head < kv_heads; ++head) {
            const Tensor rotated = apply_rope(slice_head(k, head, head_dim), kv_rows,
                                              options.key_position_offset, rope.theta, rope.pairing);
            write_head(rotated, head, head_dim, k_values, kv_width);
        }
        k_rotated_storage = Tensor(k.shape(), std::move(k_values));
        k_rotated = &*k_rotated_storage;
    }

    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<float> result(q_rows * q_width, 0.0F);
    std::vector<double> scores(kv_rows);
    for (std::size_t head = 0; head < q_heads; ++head) {
        const std::size_t kv_head = head / group;
        for (std::size_t q_row = 0; q_row < q_rows; ++q_row) {
            const std::size_t query_position = options.query_position_offset + q_row;
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::size_t kv_row = 0; kv_row < kv_rows; ++kv_row) {
                const bool masked =
                    options.causal && (options.key_position_offset + kv_row > query_position);
                if (masked) {
                    scores[kv_row] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                double dot = 0.0;
                for (std::size_t col = 0; col < head_dim; ++col)
                    dot += static_cast<double>(q_rotated->values()[q_row * q_width + head * head_dim + col]) *
                           static_cast<double>(k_rotated->values()[kv_row * kv_width + kv_head * head_dim + col]);
                scores[kv_row] = dot * scale;
                maximum = std::max(maximum, scores[kv_row]);
            }
            if (!std::isfinite(maximum))
                throw std::invalid_argument("attention query position precedes all keys");
            double sum = 0.0;
            for (std::size_t kv_row = 0; kv_row < kv_rows; ++kv_row) {
                scores[kv_row] = std::isfinite(scores[kv_row]) ? std::exp(scores[kv_row] - maximum) : 0.0;
                sum += scores[kv_row];
            }
            for (std::size_t col = 0; col < head_dim; ++col) {
                double weighted = 0.0;
                for (std::size_t kv_row = 0; kv_row < kv_rows; ++kv_row)
                    weighted += scores[kv_row] * static_cast<double>(
                        v.values()[kv_row * kv_width + kv_head * head_dim + col]);
                result[q_row * q_width + head * head_dim + col] =
                    static_cast<float>(weighted / sum);
            }
        }
    }
    return Tensor({q_rows, q_width}, std::move(result));
}

} // namespace numi
