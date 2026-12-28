#pragma once

#include "numi/config.hpp"
#include "numi/transformer.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace numi {

// Runtime reasoning-effort control: one model, no separate weights. Higher
// effort spends more generation passes (one greedy pass, then sampled
// passes whose candidate answers are majority-selected) under explicit
// token/pass budgets. This is a compute budget, not a reasoning trace:
// the model was not necessarily trained to produce one, and extra passes
// do not guarantee better answers.
enum class ReasoningEffort {
    none,
    low,
    medium,
    high,
    max,
};

struct ReasoningConfig {
    ReasoningEffort effort = ReasoningEffort::none;
    // Hard caps enforced by the controller. `none` always means exactly one
    // greedy pass and no verification, regardless of other fields being at
    // their defaults. Throws std::invalid_argument from validate() on a
    // zero budget, verification with fewer than two passes, or settings
    // inconsistent with the effort level.
    std::size_t max_passes = 1;
    std::size_t max_internal_tokens = 0;
    bool verification_passes = false;

    void validate() const;
};

// Preset budgets per level. These are configuration defaults (hard caps
// below), not empirically optimal values for any model.
[[nodiscard]] ReasoningConfig reasoning_config_for(ReasoningEffort effort);

struct ReasoningReport {
    ReasoningEffort requested = ReasoningEffort::none;
    std::size_t passes_planned = 0;
    std::size_t passes_used = 0;
    std::size_t internal_tokens_generated = 0; // across all passes, including discarded candidates
    bool budget_exhausted = false;
    bool cancelled = false;
    // True only when every planned pass ran within budget and was not
    // cancelled. An early EOS stop still counts as completed.
    bool completed = false;
};

struct ReasoningResult {
    std::vector<std::size_t> token_ids;
    ReasoningReport report;
};

struct ReasoningOptions {
    std::size_t answer_length = 1;
    std::optional<std::size_t> eos_token_id;
    float sampling_temperature = 0.7F; // passes after the first, when verification runs
    std::uint64_t seed = 0;
    const std::atomic<bool>* cancellation = nullptr; // checked between tokens and passes
};

// Generates an answer under the given effort configuration: pass 0 is
// greedy; with verification, further passes sample candidates (seeded by
// `seed` + pass index) and the majority candidate wins, ties going to the
// earliest pass. Stops starting passes when the internal-token budget
// would be exceeded or cancellation is requested; tokens from completed
// passes are still returned in that case, with report.completed=false.
// Throws std::invalid_argument on an invalid config, an empty prompt, a
// zero answer_length, or a non-finite/non-positive sampling temperature.
[[nodiscard]] ReasoningResult generate_with_effort(const Transformer& model,
                                                   const std::vector<std::size_t>& prompt,
                                                   const ReasoningConfig& config,
                                                   const ReasoningOptions& options);

} // namespace numi
