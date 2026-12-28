#include "numi/inference.hpp"

#include <utility>

namespace numi {

Model Model::load(const std::filesystem::path& path, const ModelConfig& config,
                  const ModelWeightNames& names, const LoadOptions& options) {
    Transformer model = build_model(config, WeightFile::open(path, options), names, options);
    return Model(std::move(model));
}

Tensor Model::forward(const std::vector<std::size_t>& token_ids) const {
    return model_.forward(token_ids);
}

std::vector<std::size_t> Model::generate(const std::vector<std::size_t>& prompt,
                                         const GenerationConfig& cfg) const {
    if (cfg.greedy) {
        return greedy_generate(model_, prompt, cfg.max_new_tokens, cfg.eos_token_id);
    }
    return numi::generate(model_, prompt, cfg.max_new_tokens, cfg.eos_token_id, cfg.sampling);
}

} // namespace numi
