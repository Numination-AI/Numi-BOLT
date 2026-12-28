#include "numi/reasoning.hpp"

#include "numi/sampling.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace numi {
namespace {

constexpr std::size_t kHardInternalTokenCap = 1'000'000;
constexpr std::size_t kHardPassCap = 64;

bool cancelled(const ReasoningOptions& options) {
    return options.cancellation != nullptr && options.cancellation->load(std::memory_order_relaxed);
}

// One generation pass over a fresh cache. On cancellation the partial
// candidate is returned with complete=false.
struct PassResult {
    std::vector<std::size_t> tokens;
    bool complete = false;
};

PassResult run_pass(const Transformer& model, const std::vector<std::size_t>& prompt, std::size_t answer_length,
                    bool sampled, float temperature, std::uint64_t seed,
                    const std::optional<std::size_t>& eos_token_id, const ReasoningOptions& options,
                    std::size_t& internal_tokens) {
    const ModelConfig& config = model.config();
    KvCache cache(config.num_layers, config.max_sequence_length);
    Tensor logits = model.prefill(prompt, cache);
    std::size_t length = prompt.size();

    PassResult result;
    while (result.tokens.size() < answer_length) {
        if (cancelled(options)) return result;
        const std::size_t vocab = config.vocab_size;
        const std::size_t last_row = (logits.shape()[0] - 1) * vocab;
        std::vector<float> last_logits(logits.values().begin() + static_cast<std::ptrdiff_t>(last_row),
                                       logits.values().begin() + static_cast<std::ptrdiff_t>(last_row + vocab));
        const Tensor row({1, vocab}, std::move(last_logits));
        const std::size_t next =
            sampled ? sample_token(row, SamplingOptions{temperature, 0, 1.0F, seed}) : greedy_token(row);
        result.tokens.push_back(next);
        ++internal_tokens;
        if (eos_token_id.has_value() && next == *eos_token_id) {
            result.complete = true;
            return result;
        }
        if (result.tokens.size() >= answer_length || length >= config.max_sequence_length) {
            result.complete = true;
            return result;
        }
        logits = model.decode_token(next, length, cache);
        ++length;
    }
    result.complete = true;
    return result;
}

} // namespace

void ReasoningConfig::validate() const {
    if (max_passes == 0 || max_passes > kHardPassCap)
        throw std::invalid_argument("reasoning max_passes out of range");
    if (max_internal_tokens == 0 || max_internal_tokens > kHardInternalTokenCap)
        throw std::invalid_argument("reasoning internal token budget out of range");
    if (effort == ReasoningEffort::none && (max_passes != 1 || verification_passes))
        throw std::invalid_argument("reasoning effort none requires one unverified pass");
    if (verification_passes && max_passes < 2)
        throw std::invalid_argument("verification requires at least two passes");
}

ReasoningConfig reasoning_config_for(ReasoningEffort effort) {
    ReasoningConfig config;
    config.effort = effort;
    switch (effort) {
    case ReasoningEffort::none:
        config.max_passes = 1;
        config.max_internal_tokens = kHardInternalTokenCap;
        config.verification_passes = false;
        break;
    case ReasoningEffort::low:
        config.max_passes = 3;
        config.max_internal_tokens = 4096;
        config.verification_passes = true;
        break;
    case ReasoningEffort::medium:
        config.max_passes = 5;
        config.max_internal_tokens = 16384;
        config.verification_passes = true;
        break;
    case ReasoningEffort::high:
        config.max_passes = 9;
        config.max_internal_tokens = 65536;
        config.verification_passes = true;
        break;
    case ReasoningEffort::max:
        config.max_passes = 17;
        config.max_internal_tokens = 262144;
        config.verification_passes = true;
        break;
    }
    return config;
}

ReasoningResult generate_with_effort(const Transformer& model, const std::vector<std::size_t>& prompt,
                                     const ReasoningConfig& config, const ReasoningOptions& options) {
    config.validate();
    if (prompt.empty()) throw std::invalid_argument("prompt cannot be empty");
    if (options.answer_length == 0) throw std::invalid_argument("answer length must be non-zero");
    if (options.answer_length > config.max_internal_tokens)
        throw std::invalid_argument("answer length exceeds the internal token budget");
    if (!(options.sampling_temperature > 0.0F) || !std::isfinite(options.sampling_temperature))
        throw std::invalid_argument("sampling temperature must be finite and positive");

    ReasoningResult result;
    ReasoningReport& report = result.report;
    report.requested = config.effort;
    report.passes_planned = config.verification_passes ? config.max_passes : 1;

    std::vector<std::vector<std::size_t>> candidates;
    for (std::size_t pass = 0; pass < report.passes_planned; ++pass) {
        if (cancelled(options)) {
            report.cancelled = true;
            break;
        }
        if (pass > 0 && report.internal_tokens_generated + options.answer_length > config.max_internal_tokens) {
            report.budget_exhausted = true;
            break;
        }
        PassResult candidate = run_pass(model, prompt, options.answer_length, pass > 0,
                                        options.sampling_temperature, options.seed + pass,
                                        options.eos_token_id, options, report.internal_tokens_generated);
        ++report.passes_used;
        if (!candidate.complete) {
            report.cancelled = cancelled(options);
            if (candidates.empty()) result.token_ids = std::move(candidate.tokens);
            break;
        }
        candidates.push_back(std::move(candidate.tokens));
    }

    if (!candidates.empty()) {
        // Majority vote over complete candidates; ties keep the earliest pass.
        std::size_t best = 0;
        std::size_t best_votes = 0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            std::size_t votes = 0;
            for (const auto& other : candidates)
                if (other == candidates[i]) ++votes;
            if (votes > best_votes) {
                best_votes = votes;
                best = i;
            }
        }
        result.token_ids = candidates[best];
    }
    report.completed = !report.cancelled && !report.budget_exhausted && report.passes_used == report.passes_planned;
    return result;
}

} // namespace numi
