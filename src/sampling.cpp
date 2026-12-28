#include "numi/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace numi {

std::size_t greedy_token(const Tensor& logits) {
    if (logits.values().empty()) throw std::invalid_argument("logits cannot be empty");
    std::size_t best = 0;
    for (std::size_t i = 1; i < logits.values().size(); ++i)
        if (logits.values()[i] > logits.values()[best]) best = i;
    return best;
}

std::size_t sample_token(const Tensor& logits, const SamplingOptions& options) {
    const std::size_t count = logits.values().size();
    if (count == 0) throw std::invalid_argument("logits cannot be empty");
    if (!(options.temperature > 0.0F) || !std::isfinite(options.temperature))
        throw std::invalid_argument("temperature must be finite and positive");
    if (!(options.top_p > 0.0F) || options.top_p > 1.0F || !std::isfinite(options.top_p))
        throw std::invalid_argument("top_p must be in (0, 1]");
    if (options.top_k > count) throw std::invalid_argument("top_k exceeds the vocabulary size");

    std::vector<float> probabilities = logits.scale(1.0F / options.temperature).values();
    // Softmax over the flattened logits without materializing a new tensor shape.
    const Tensor flat = Tensor({1, count}, std::move(probabilities)).softmax();
    probabilities = flat.values();

    if (options.top_k > 0 || options.top_p < 1.0F) {
        std::vector<std::size_t> order(count);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::sort(order.begin(), order.end(),
                  [&probabilities](std::size_t a, std::size_t b) { return probabilities[a] > probabilities[b]; });
        std::vector<bool> keep(count, false);
        double cumulative = 0.0;
        for (std::size_t rank = 0; rank < order.size(); ++rank) {
            if (options.top_k > 0 && rank >= options.top_k) break;
            if (options.top_k == 0 && rank > 0 && cumulative >= options.top_p) break;
            keep[order[rank]] = true;
            cumulative += probabilities[order[rank]];
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            if (!keep[i]) probabilities[i] = 0.0F;
            sum += probabilities[i];
        }
        for (float& probability : probabilities) probability = static_cast<float>(probability / sum);
    }

    std::mt19937_64 generator(options.seed);
    const double draw = std::generate_canonical<double, 53>(generator);
    double cumulative = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        cumulative += probabilities[i];
        if (draw < cumulative) return i;
    }
    return count - 1;
}

std::vector<std::size_t> greedy_generate(const Transformer& model, std::vector<std::size_t> prompt,
                                         std::size_t max_new_tokens, std::optional<std::size_t> eos_token_id) {
    std::vector<std::size_t> generated;
    for (std::size_t step = 0; step < max_new_tokens; ++step) {
        const Tensor logits = model.forward(prompt);
        const std::size_t vocab = model.config().vocab_size;
        const std::size_t last_row = (prompt.size() - 1) * vocab;
        std::vector<float> last_logits(logits.values().begin() + static_cast<std::ptrdiff_t>(last_row),
                                       logits.values().begin() + static_cast<std::ptrdiff_t>(last_row + vocab));
        const std::size_t next = greedy_token(Tensor({1, vocab}, std::move(last_logits)));
        generated.push_back(next);
        prompt.push_back(next);
        if (eos_token_id.has_value() && next == *eos_token_id) break;
    }
    return generated;
}

} // namespace numi
