#pragma once

#include "numi/tensor.hpp"

#include <cstddef>

namespace numi {

// Which components of a head vector rotate together. No convention is
// assumed to match any particular trained model; the caller picks one.
enum class RopePairing {
    interleaved, // pairs (0,1), (2,3), ... (adjacent components)
    split_half,  // pairs (i, i + head_dim/2) (rotate-half layout)
};

// Applies rotary positional embeddings to the last dimension of x, which is
// treated as head_dim. Rows are grouped into sequences of sequence_length
// rows; the row at offset r in its sequence is rotated at position
// start_position + r, using frequencies theta^(-2i/head_dim) for pair i.
// Throws std::invalid_argument on an odd or too-small head_dim, a
// non-divisible row count, a zero sequence_length, or a non-finite or
// non-positive theta.
[[nodiscard]] Tensor apply_rope(const Tensor& x, std::size_t sequence_length,
                                std::size_t start_position, double theta,
                                RopePairing pairing);

} // namespace numi
