#include "numi/config.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace numi {

void ModelConfig::validate() const {
    if (vocab_size == 0 || hidden_size == 0 || intermediate_size == 0 || num_layers == 0 ||
        num_attention_heads == 0 || num_key_value_heads == 0 || max_sequence_length == 0)
        throw std::invalid_argument("model dimensions must be non-zero");
    if (hidden_size % num_attention_heads != 0)
        throw std::invalid_argument("hidden size must be a multiple of the attention head count");
    if (num_attention_heads % num_key_value_heads != 0)
        throw std::invalid_argument("key/value head count must divide the attention head count");
    if (!(rms_epsilon > 0.0F) || !std::isfinite(rms_epsilon))
        throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
    if (!(rope_theta > 0.0) || !std::isfinite(rope_theta))
        throw std::invalid_argument("RoPE theta must be finite and positive");
    if (head_dim() < 2 || head_dim() % 2 != 0)
        throw std::invalid_argument("head dimension must be even and at least 2");
    const std::size_t max = std::numeric_limits<std::size_t>::max();
    const auto overflows = [max](std::size_t a, std::size_t b) { return a > max / b; };
    if (overflows(num_key_value_heads, head_dim()) || overflows(vocab_size, hidden_size) ||
        overflows(max_sequence_length, hidden_size))
        throw std::invalid_argument("model dimension product overflow");
}

} // namespace numi
