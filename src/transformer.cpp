#include "numi/transformer.hpp"

#include "numi/attention.hpp"
#include "numi/rope.hpp"

#include <stdexcept>
#include <utility>

namespace numi {
namespace {

void require_shape(const Tensor& tensor, std::size_t rows, std::size_t columns, const char* message) {
    if (tensor.shape() != std::vector<std::size_t>({rows, columns}))
        throw std::invalid_argument(message);
}

void require_weight(const Tensor& tensor, std::size_t width, const char* message) {
    if (tensor.shape() != std::vector<std::size_t>({width})) throw std::invalid_argument(message);
}

// Applies RoPE to each head slice of a [rows, heads * head_dim] tensor at
// one absolute position per slice row group (rows is 1 in incremental use).
Tensor rotate_heads(const Tensor& x, std::size_t heads, std::size_t head_dim, std::size_t position,
                    const ModelConfig& config) {
    const std::size_t rows = x.shape()[0];
    const std::size_t width = x.shape()[1];
    std::vector<float> values = x.values();
    for (std::size_t head = 0; head < heads; ++head) {
        std::vector<float> slice(rows * head_dim);
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t col = 0; col < head_dim; ++col)
                slice[row * head_dim + col] = values[row * width + head * head_dim + col];
        const Tensor rotated =
            apply_rope(Tensor({rows, head_dim}, slice), rows, position, config.rope_theta, config.rope_pairing);
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t col = 0; col < head_dim; ++col)
                values[row * width + head * head_dim + col] = rotated.values()[row * head_dim + col];
    }
    return Tensor(x.shape(), std::move(values));
}

} // namespace

DecoderBlock::DecoderBlock(ModelConfig config, DecoderWeights weights)
    : config_(config), weights_(std::move(weights)) {
    config_.validate();
    const std::size_t hidden = config_.hidden_size;
    const std::size_t kv_width = config_.num_key_value_heads * config_.head_dim();
    require_weight(weights_.attention_norm_weight, hidden, "attention norm weight must be [hidden]");
    require_shape(weights_.wq, hidden, hidden, "wq must be [hidden, hidden]");
    require_shape(weights_.wk, hidden, kv_width, "wk must be [hidden, kv_width]");
    require_shape(weights_.wv, hidden, kv_width, "wv must be [hidden, kv_width]");
    require_shape(weights_.wo, hidden, hidden, "wo must be [hidden, hidden]");
    require_weight(weights_.ffn_norm_weight, hidden, "ffn norm weight must be [hidden]");
    require_shape(weights_.w_gate, hidden, config_.intermediate_size, "w_gate must be [hidden, intermediate]");
    require_shape(weights_.w_up, hidden, config_.intermediate_size, "w_up must be [hidden, intermediate]");
    require_shape(weights_.w_down, config_.intermediate_size, hidden, "w_down must be [intermediate, hidden]");
}

Tensor DecoderBlock::forward(const Tensor& x) const {
    if (x.rank() != 2 || x.shape()[1] != config_.hidden_size)
        throw std::invalid_argument("decoder input must be [sequence_length, hidden]");
    if (x.shape()[0] > config_.max_sequence_length)
        throw std::invalid_argument("sequence length exceeds the configured maximum");

    const Tensor normalized = x.rms_norm(weights_.attention_norm_weight, config_.rms_epsilon);
    AttentionOptions options;
    options.rope = RopeConfig{config_.rope_theta, config_.rope_pairing};
    const Tensor attended = attention(normalized.matmul(weights_.wq), normalized.matmul(weights_.wk),
                                      normalized.matmul(weights_.wv), config_.head_dim(), options);
    const Tensor after_attention = x.add(attended.matmul(weights_.wo));

    const Tensor ffn_input = after_attention.rms_norm(weights_.ffn_norm_weight, config_.rms_epsilon);
    const Tensor gated = ffn_input.matmul(weights_.w_gate).silu().multiply(ffn_input.matmul(weights_.w_up));
    return after_attention.add(gated.matmul(weights_.w_down));
}

Tensor DecoderBlock::forward_token(const Tensor& x, KvCache& cache, std::size_t layer, std::size_t position) const {
    if (x.rank() != 2 || x.shape()[0] != 1 || x.shape()[1] != config_.hidden_size)
        throw std::invalid_argument("decoder token input must be [1, hidden]");
    if (position >= config_.max_sequence_length)
        throw std::invalid_argument("position exceeds the configured maximum");

    const Tensor normalized = x.rms_norm(weights_.attention_norm_weight, config_.rms_epsilon);
    const Tensor q = rotate_heads(normalized.matmul(weights_.wq), config_.num_attention_heads,
                                  config_.head_dim(), position, config_);
    const Tensor k_new = rotate_heads(normalized.matmul(weights_.wk), config_.num_key_value_heads,
                                      config_.head_dim(), position, config_);
    const Tensor v_new = normalized.matmul(weights_.wv);
    cache.append(layer, k_new, v_new);

    AttentionOptions options;
    options.query_position_offset = position;
    const Tensor attended = attention(q, cache.keys(layer), cache.values(layer), config_.head_dim(), options);
    const Tensor after_attention = x.add(attended.matmul(weights_.wo));

    const Tensor ffn_input = after_attention.rms_norm(weights_.ffn_norm_weight, config_.rms_epsilon);
    const Tensor gated = ffn_input.matmul(weights_.w_gate).silu().multiply(ffn_input.matmul(weights_.w_up));
    return after_attention.add(gated.matmul(weights_.w_down));
}

Transformer::Transformer(ModelConfig config, TransformerWeights weights)
    : config_(config),
      embedding_(std::move(weights.embedding)),
      blocks_(),
      final_norm_weight_(std::move(weights.final_norm_weight)),
      lm_head_(std::move(weights.lm_head)) {
    config_.validate();
    require_shape(embedding_, config_.vocab_size, config_.hidden_size, "embedding must be [vocab, hidden]");
    require_weight(final_norm_weight_, config_.hidden_size, "final norm weight must be [hidden]");
    if (weights.layers.size() != config_.num_layers)
        throw std::invalid_argument("layer count does not match the config");
    if (!config_.tie_word_embeddings && !lm_head_.has_value())
        throw std::invalid_argument("lm_head is required when embeddings are not tied");
    if (lm_head_.has_value())
        require_shape(*lm_head_, config_.hidden_size, config_.vocab_size, "lm_head must be [hidden, vocab]");
    if (config_.tie_word_embeddings) embedding_transposed_ = embedding_.transpose();
    blocks_.reserve(weights.layers.size());
    for (DecoderWeights& layer : weights.layers) blocks_.emplace_back(config_, std::move(layer));
}

Tensor Transformer::forward(const std::vector<std::size_t>& token_ids) const {
    if (token_ids.empty()) throw std::invalid_argument("token sequence cannot be empty");
    if (token_ids.size() > config_.max_sequence_length)
        throw std::invalid_argument("sequence length exceeds the configured maximum");
    for (const std::size_t id : token_ids)
        if (id >= config_.vocab_size) throw std::out_of_range("token id beyond the vocabulary");

    std::vector<float> embedded(token_ids.size() * config_.hidden_size);
    for (std::size_t row = 0; row < token_ids.size(); ++row)
        for (std::size_t col = 0; col < config_.hidden_size; ++col)
            embedded[row * config_.hidden_size + col] =
                embedding_.values()[token_ids[row] * config_.hidden_size + col];
    Tensor hidden({token_ids.size(), config_.hidden_size}, std::move(embedded));

    for (const DecoderBlock& block : blocks_) hidden = block.forward(hidden);

    return logit_rows(hidden);
}

Tensor Transformer::embed_token(std::size_t token_id) const {
    const std::size_t offset = token_id * config_.hidden_size;
    std::vector<float> row(embedding_.values().begin() + static_cast<std::ptrdiff_t>(offset),
                           embedding_.values().begin() + static_cast<std::ptrdiff_t>(offset + config_.hidden_size));
    return Tensor({1, config_.hidden_size}, std::move(row));
}

Tensor Transformer::logit_rows(const Tensor& hidden) const {
    const Tensor normalized = hidden.rms_norm(final_norm_weight_, config_.rms_epsilon);
    if (config_.tie_word_embeddings) return normalized.matmul(*embedding_transposed_);
    return normalized.matmul(*lm_head_);
}

void Transformer::check_cache(const KvCache& cache, std::size_t expected_length) const {
    if (cache.num_layers() != config_.num_layers)
        throw std::invalid_argument("KV cache layer count does not match the model");
    for (std::size_t layer = 0; layer < cache.num_layers(); ++layer)
        if (cache.length(layer) != expected_length)
            throw std::invalid_argument("KV cache position does not continue the cached prefix");
}

Tensor Transformer::prefill(const std::vector<std::size_t>& token_ids, KvCache& cache) const {
    if (token_ids.empty()) throw std::invalid_argument("token sequence cannot be empty");
    if (token_ids.size() > config_.max_sequence_length)
        throw std::invalid_argument("sequence length exceeds the configured maximum");
    for (const std::size_t id : token_ids)
        if (id >= config_.vocab_size) throw std::out_of_range("token id beyond the vocabulary");
    check_cache(cache, 0);

    std::vector<float> hidden_rows;
    hidden_rows.reserve(token_ids.size() * config_.hidden_size);
    for (std::size_t position = 0; position < token_ids.size(); ++position) {
        Tensor hidden = embed_token(token_ids[position]);
        for (std::size_t layer = 0; layer < blocks_.size(); ++layer)
            hidden = blocks_[layer].forward_token(hidden, cache, layer, position);
        hidden_rows.insert(hidden_rows.end(), hidden.values().begin(), hidden.values().end());
    }
    return logit_rows(Tensor({token_ids.size(), config_.hidden_size}, std::move(hidden_rows)));
}

Tensor Transformer::decode_token(std::size_t token_id, std::size_t position, KvCache& cache) const {
    if (token_id >= config_.vocab_size) throw std::out_of_range("token id beyond the vocabulary");
    if (position >= config_.max_sequence_length)
        throw std::invalid_argument("position exceeds the configured maximum");
    check_cache(cache, position);

    Tensor hidden = embed_token(token_id);
    for (std::size_t layer = 0; layer < blocks_.size(); ++layer)
        hidden = blocks_[layer].forward_token(hidden, cache, layer, position);
    return logit_rows(hidden);
}

} // namespace numi
