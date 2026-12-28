#include "numi/rope.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace numi {

Tensor apply_rope(const Tensor& x, std::size_t sequence_length, std::size_t start_position, double theta,
                  RopePairing pairing) {
    if (x.shape().empty()) throw std::invalid_argument("tensor shape cannot be empty");
    if (!(theta > 0.0) || !std::isfinite(theta))
        throw std::invalid_argument("RoPE theta must be finite and positive");
    if (sequence_length == 0) throw std::invalid_argument("RoPE sequence length must be non-zero");
    const std::size_t head_dim = x.shape().back();
    if (head_dim < 2 || head_dim % 2 != 0)
        throw std::invalid_argument("RoPE head dimension must be even and at least 2");
    const std::size_t rows = x.size() / head_dim;
    if (rows % sequence_length != 0)
        throw std::invalid_argument("RoPE row count must be a multiple of the sequence length");
    if (start_position > std::numeric_limits<std::size_t>::max() - sequence_length)
        throw std::invalid_argument("RoPE start position overflow");

    const std::size_t half = head_dim / 2;
    std::vector<double> frequencies(half);
    for (std::size_t pair = 0; pair < half; ++pair)
        frequencies[pair] = std::pow(theta, -2.0 * static_cast<double>(pair) / static_cast<double>(head_dim));

    std::vector<float> result(x.size());
    const std::vector<float>& values = x.values();
    for (std::size_t row = 0; row < rows; ++row) {
        const double position = static_cast<double>(start_position + row % sequence_length);
        const std::size_t offset = row * head_dim;
        for (std::size_t pair = 0; pair < half; ++pair) {
            const double angle = position * frequencies[pair];
            const double cosine = std::cos(angle);
            const double sine = std::sin(angle);
            const std::size_t first = pairing == RopePairing::interleaved ? 2 * pair : pair;
            const std::size_t second = pairing == RopePairing::interleaved ? 2 * pair + 1 : pair + half;
            const double a = values[offset + first];
            const double b = values[offset + second];
            result[offset + first] = static_cast<float>(a * cosine - b * sine);
            result[offset + second] = static_cast<float>(a * sine + b * cosine);
        }
    }
    return Tensor(x.shape(), std::move(result));
}

} // namespace numi
