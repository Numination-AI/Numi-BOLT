#pragma once

#include "numi/rope.hpp"

#include <cstddef>

namespace numi {

// Internal, validated model dimensions. This is the runtime's own
// configuration type, independent of any artifact or file schema; filling
// it from an external artifact is the loader's job.
// Throws std::invalid_argument from validate() on zero dimensions, a hidden
// size not divisible by the query head count, a KV head count that does not
// divide the query head count, or invalid epsilon/theta values.
struct ModelConfig {
    std::size_t vocab_size = 0;
    std::size_t hidden_size = 0;
    std::size_t intermediate_size = 0;
    std::size_t num_layers = 0;
    std::size_t num_attention_heads = 0;
    std::size_t num_key_value_heads = 0;
    std::size_t max_sequence_length = 0;
    float rms_epsilon = 1.0e-5F;
    double rope_theta = 10000.0;
    RopePairing rope_pairing = RopePairing::interleaved;
    bool tie_word_embeddings = false;

    [[nodiscard]] std::size_t head_dim() const {
        return num_attention_heads == 0 ? 0 : hidden_size / num_attention_heads;
    }
    void validate() const;
};

} // namespace numi
