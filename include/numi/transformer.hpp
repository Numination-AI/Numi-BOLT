#pragma once

#include "numi/config.hpp"
#include "numi/tensor.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace numi {

// Weights of one pre-norm decoder block. Matrices use the runtime layout
// [input_dim, output_dim] (row-major), applied as x.matmul(weight). This is
// the engine's internal convention only; how an external artifact maps onto
// it is the loader's responsibility. Shapes are validated against the
// ModelConfig at construction; std::invalid_argument on any mismatch.
struct DecoderWeights {
    Tensor attention_norm_weight; // [hidden]
    Tensor wq;                    // [hidden, hidden]
    Tensor wk;                    // [hidden, num_kv_heads * head_dim]
    Tensor wv;                    // [hidden, num_kv_heads * head_dim]
    Tensor wo;                    // [hidden, hidden]
    Tensor ffn_norm_weight;       // [hidden]
    Tensor w_gate;                // [hidden, intermediate]
    Tensor w_up;                  // [hidden, intermediate]
    Tensor w_down;                // [intermediate, hidden]
};

// Pre-normalized decoder block (RMSNorm -> GQA with RoPE -> residual ->
// RMSNorm -> SwiGLU -> residual), matching docs/ARCHITECTURE.md.
class DecoderBlock {
public:
    DecoderBlock(ModelConfig config, DecoderWeights weights);

    // x must be [sequence_length, hidden] with sequence_length within the
    // configured maximum. Throws std::invalid_argument otherwise.
    [[nodiscard]] Tensor forward(const Tensor& x) const;

private:
    ModelConfig config_;
    DecoderWeights weights_;
};

struct TransformerWeights {
    Tensor embedding; // [vocab, hidden]
    std::vector<DecoderWeights> layers;
    Tensor final_norm_weight;              // [hidden]
    std::optional<Tensor> lm_head;         // [hidden, vocab]; required unless embeddings are tied
};

// Decoder-only Transformer assembled from a validated ModelConfig and
// explicit weights. No artifact parsing happens here.
class Transformer {
public:
    Transformer(ModelConfig config, TransformerWeights weights);

    // Runs embeddings, every block, the final norm, and the LM head.
    // token_ids must be non-empty, within the configured sequence length,
    // and below vocab_size. Returns logits [sequence_length, vocab].
    // Throws std::invalid_argument on an empty/overlong prompt and
    // std::out_of_range on a token id beyond the vocabulary.
    [[nodiscard]] Tensor forward(const std::vector<std::size_t>& token_ids) const;
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }

private:
    ModelConfig config_;
    Tensor embedding_;
    std::vector<DecoderBlock> blocks_;
    Tensor final_norm_weight_;
    std::optional<Tensor> lm_head_;
};

} // namespace numi
