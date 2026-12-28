#pragma once

#include "numi/config.hpp"
#include "numi/sampling.hpp"
#include "numi/transformer.hpp"
#include "numi/weight_loader.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <vector>

namespace numi {

// Generation behavior for Model::generate.
struct GenerationConfig {
    std::size_t max_new_tokens = 16;
    std::optional<std::size_t> eos_token_id;
    // When true the greedy path is used; otherwise sampled generation with
    // `sampling` is used. KV cache is always used for the incremental steps.
    bool greedy = true;
    SamplingOptions sampling;
};

// High-level inference API: loads a SafeTensors checkpoint into a Transformer
// and exposes forward pass and autoregressive generation with KV-cache reuse.
// All validation is performed at load time; a failed load leaves no partial model.
class Model {
public:
    // Loads a checkpoint from `path` (SafeTensors) and builds the model.
    // Throws WeightLoadError on an invalid/incompatible checkpoint and
    // std::invalid_argument on a configuration mismatch.
    [[nodiscard]] static Model load(const std::filesystem::path& path, const ModelConfig& config,
                                    const ModelWeightNames& names = {},
                                    const LoadOptions& options = {});

    [[nodiscard]] const Transformer& transformer() const noexcept { return model_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return model_.config(); }

    // Full (non-incremental) forward pass: returns logits [sequence_length, vocab].
    [[nodiscard]] Tensor forward(const std::vector<std::size_t>& token_ids) const;

    // Autoregressive generation with KV-cache reuse. The prompt is prefilled
    // once and each new token is decoded incrementally. Returns only the
    // generated ids. Throws std::invalid_argument on an empty prompt.
    [[nodiscard]] std::vector<std::size_t> generate(const std::vector<std::size_t>& prompt,
                                                    const GenerationConfig& cfg) const;

private:
    explicit Model(Transformer model) : model_(std::move(model)) {}
    Transformer model_;
};

} // namespace numi
