#include "numi/attention.hpp"
#include "numi/config.hpp"
#include "numi/kv_cache.hpp"
#include "numi/reasoning.hpp"
#include "numi/rope.hpp"
#include "numi/sampling.hpp"
#include "numi/tensor.hpp"
#include "numi/transformer.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAILED: " << message << '\n'; std::exit(EXIT_FAILURE); }
}
template <typename Exception, typename Fn>
void require_throws(Fn&& fn, const char* message) {
    bool thrown = false;
    try { fn(); } catch (const Exception&) { thrown = true; }
    require(thrown, message);
}
bool near(float actual, double expected, double tolerance = 1.0e-5) {
    return std::abs(static_cast<double>(actual) - expected) < tolerance;
}
numi::Tensor filled(std::vector<std::size_t> shape, float value) {
    std::size_t count = 1;
    for (const std::size_t dim : shape) count *= dim;
    return numi::Tensor(std::move(shape), std::vector<float>(count, value));
}
numi::ModelConfig tiny_config() {
    numi::ModelConfig config;
    config.vocab_size = 11;
    config.hidden_size = 8;
    config.intermediate_size = 16;
    config.num_layers = 2;
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.max_sequence_length = 16;
    config.tie_word_embeddings = true;
    return config;
}
numi::DecoderWeights tiny_layer_weights(const numi::ModelConfig& config, std::uint64_t seed) {
    const std::size_t hidden = config.hidden_size;
    const std::size_t kv_width = config.num_key_value_heads * config.head_dim();
    return numi::DecoderWeights{
        filled({hidden}, 1.0F),
        numi::Tensor::random_normal({hidden, hidden}, 0.1F, seed),
        numi::Tensor::random_normal({hidden, kv_width}, 0.1F, seed + 1),
        numi::Tensor::random_normal({hidden, kv_width}, 0.1F, seed + 2),
        numi::Tensor::random_normal({hidden, hidden}, 0.1F, seed + 3),
        filled({hidden}, 1.0F),
        numi::Tensor::random_normal({hidden, config.intermediate_size}, 0.1F, seed + 4),
        numi::Tensor::random_normal({hidden, config.intermediate_size}, 0.1F, seed + 5),
        numi::Tensor::random_normal({config.intermediate_size, hidden}, 0.1F, seed + 6),
    };
}
numi::Transformer tiny_transformer(bool tied) {
    numi::ModelConfig config = tiny_config();
    config.tie_word_embeddings = tied;
    std::vector<numi::DecoderWeights> layers;
    for (std::size_t layer = 0; layer < config.num_layers; ++layer)
        layers.push_back(tiny_layer_weights(config, 200 + 10 * layer));
    const std::optional<numi::Tensor> lm_head =
        tied ? std::nullopt
             : std::optional<numi::Tensor>(
                   numi::Tensor::random_normal({config.hidden_size, config.vocab_size}, 0.1F, 300));
    numi::TransformerWeights weights{
        numi::Tensor::random_normal({config.vocab_size, config.hidden_size}, 0.1F, 100),
        std::move(layers),
        filled({config.hidden_size}, 1.0F),
        lm_head,
    };
    return numi::Transformer(config, std::move(weights));
}
void test_seeded_initialization() {
    const auto a = numi::Tensor::random_normal({4, 8}, 0.02F, 1234);
    const auto b = numi::Tensor::random_normal({4, 8}, 0.02F, 1234);
    const auto c = numi::Tensor::random_normal({4, 8}, 0.02F, 4321);
    require(a.values() == b.values(), "same seed reproduces weights");
    require(a.values() != c.values(), "different seeds change weights");
}
void test_matmul() {
    const numi::Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
    const numi::Tensor b({3, 2}, {7, 8, 9, 10, 11, 12});
    const auto c = a.matmul(b);
    require(c.shape() == std::vector<std::size_t>({2, 2}), "matmul shape");
    require(std::abs(c.at(0, 0) - 58.0F) < 1.0e-5F, "matmul first value");
    require(std::abs(c.at(1, 1) - 154.0F) < 1.0e-5F, "matmul last value");
}
void test_rms_norm() {
    const numi::Tensor input({2, 3}, {1, 2, 3, -2, 0, 2});
    const auto output = input.rms_norm();
    require(output.shape() == input.shape(), "RMSNorm preserves shape");
    for (const float value : output.values()) require(std::isfinite(value), "RMSNorm is finite");
    // Hand-computed: row {1,2,3}, mean(x^2)=14/3, eps=1e-5.
    const double scale = 1.0 / std::sqrt(14.0 / 3.0 + 1.0e-5);
    require(near(output.values()[0], 1.0 * scale), "RMSNorm first value");
    require(near(output.values()[2], 3.0 * scale), "RMSNorm third value");
    // Large values: float square (1e40) overflows float32; result must not be zero.
    const numi::Tensor large({1, 2}, {1.0e20F, -1.0e20F});
    const auto large_output = large.rms_norm();
    require(near(large_output.values()[0], 1.0), "RMSNorm large positive value");
    require(near(large_output.values()[1], -1.0), "RMSNorm large negative value");
    // Width-1 row.
    const numi::Tensor single({1, 1}, {5.0F});
    require(near(single.rms_norm().values()[0], 5.0 / std::sqrt(25.0 + 1.0e-5)), "RMSNorm width-1 value");
    // Learned gain: ones reproduce unweighted RMSNorm; {2,1,0.5} scales columns.
    const auto gained = input.rms_norm(numi::Tensor({3}, {2.0F, 1.0F, 0.5F}));
    require(near(gained.values()[0], 2.0 * scale), "weighted RMSNorm first value");
    require(near(gained.values()[1], 2.0 * scale), "weighted RMSNorm second value");
    require(near(gained.values()[2], 1.5 * scale), "weighted RMSNorm third value");
    require_throws<std::invalid_argument>([&] { (void)input.rms_norm(numi::Tensor({2}, {1, 1})); },
                                           "weighted RMSNorm bad weight shape rejected");
    require_throws<std::invalid_argument>([&] { (void)input.rms_norm(numi::Tensor({1, 3}, {1, 1, 1})); },
                                           "weighted RMSNorm rank-2 weight rejected");
}
void test_add() {
    const numi::Tensor a({2, 2}, {1, -2, 3, 4});
    const numi::Tensor b({2, 2}, {10, 20, -30, 0.5F});
    const auto c = a.add(b);
    require(c.shape() == a.shape(), "add preserves shape");
    require(near(c.values()[0], 11.0), "add first value");
    require(near(c.values()[2], -27.0), "add third value");
    require(near(c.values()[3], 4.5), "add last value");
}
void test_transpose_multiply_silu() {
    const numi::Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
    const auto t = a.transpose();
    require(t.shape() == std::vector<std::size_t>({3, 2}), "transpose shape");
    require(t.values() == std::vector<float>({1, 4, 2, 5, 3, 6}), "transpose values");
    require(a.transpose().transpose().values() == a.values(), "transpose is an involution");
    require_throws<std::invalid_argument>([] { (void)numi::Tensor({3}, {1, 2, 3}).transpose(); },
                                           "transpose rejects rank-1");
    const numi::Tensor b({2, 3}, {10, 0.5F, -2, 3, 1, 4});
    const auto product = a.multiply(b);
    require(product.shape() == a.shape(), "multiply preserves shape");
    require(near(product.values()[0], 10.0), "multiply first value");
    require(near(product.values()[4], 5.0), "multiply fifth value");
    require(near(product.values()[5], 24.0), "multiply last value");
    require_throws<std::invalid_argument>([&] { (void)a.multiply(numi::Tensor({3, 2}, {1, 2, 3, 4, 5, 6})); },
                                           "multiply shape mismatch rejected");
    // silu(0)=0, silu(1)=1/(1+e^-1), silu(-1)=-1/(1+e^1); large magnitudes saturate.
    const auto activated = numi::Tensor({1, 5}, {0.0F, 1.0F, -1.0F, 20.0F, -20.0F}).silu();
    require(near(activated.values()[0], 0.0), "silu(0)");
    require(near(activated.values()[1], 0.7310585786), "silu(1)");
    require(near(activated.values()[2], -0.2689414214), "silu(-1)");
    require(near(activated.values()[3], 20.0), "silu(20) saturates to identity");
    require(near(activated.values()[4], 0.0), "silu(-20) saturates to zero");
    const auto difference = a.subtract(b);
    require(near(difference.values()[0], -9.0), "subtract first value");
    require(near(difference.values()[5], 2.0), "subtract last value");
    require_throws<std::invalid_argument>([&] { (void)a.subtract(numi::Tensor({3, 2}, {1, 2, 3, 4, 5, 6})); },
                                           "subtract shape mismatch rejected");
    const auto scaled = a.scale(2.0F);
    require(near(scaled.values()[5], 12.0), "scale last value");
    require_throws<std::invalid_argument>([&] { (void)a.scale(std::numeric_limits<float>::infinity()); },
                                           "non-finite scale rejected");
    require_throws<std::invalid_argument>([&] { (void)a.scale(std::numeric_limits<float>::quiet_NaN()); },
                                           "NaN scale rejected");
}
void test_softmax() {
    const numi::Tensor input({2, 3}, {1, 2, 3, 1000, 1001, 1002});
    const auto output = input.softmax();
    require(output.shape() == input.shape(), "softmax preserves shape");
    // Reference: exp(x - max) / sum(exp(x - max)), computed here from exp() directly.
    const double e0 = std::exp(-2.0);
    const double e1 = std::exp(-1.0);
    const double denom = e0 + e1 + 1.0;
    require(near(output.values()[0], e0 / denom, 1.0e-6), "softmax first value");
    require(near(output.values()[2], 1.0 / denom, 1.0e-6), "softmax third value");
    // Shift-invariance: adding 1000 to every entry changes nothing (stable form).
    require(near(output.values()[3], output.values()[0], 1.0e-6), "softmax is shift-invariant");
    require(near(output.values()[5], output.values()[2], 1.0e-6), "softmax large-value last entry");
    for (std::size_t row = 0; row < 2; ++row) {
        double sum = 0.0;
        for (std::size_t col = 0; col < 3; ++col) sum += output.values()[row * 3 + col];
        require(near(static_cast<float>(sum), 1.0, 1.0e-6), "softmax rows sum to one");
    }
    const auto uniform = numi::Tensor({1, 3}, {5, 5, 5}).softmax();
    for (const float value : uniform.values()) require(near(value, 1.0 / 3.0, 1.0e-6), "softmax uniform row");
    // Last dimension on a rank-3 tensor.
    const auto rank3 = numi::Tensor({1, 2, 2}, {0, 0, 1, 3}).softmax();
    require(near(rank3.values()[1], 0.5, 1.0e-6), "softmax rank-3 uniform pair");
    require(near(rank3.values()[3], 1.0 / (1.0 + std::exp(-2.0)), 1.0e-6), "softmax rank-3 last value");
}
void test_rope() {
    using numi::RopePairing;
    const numi::Tensor x({2, 2}, {1, 0, 0, 1});
    const auto rotated = numi::apply_rope(x, 2, 0, 10000.0, RopePairing::interleaved);
    require(near(rotated.values()[0], 1.0), "rope position 0 first component");
    require(near(rotated.values()[1], 0.0), "rope position 0 second component");
    // head_dim=2: pair frequency is 1, so position 1 rotates by one radian.
    require(near(rotated.values()[2], -std::sin(1.0)), "rope position 1 first component");
    require(near(rotated.values()[3], std::cos(1.0)), "rope position 1 second component");
    // start_position shifts every row.
    const auto shifted = numi::apply_rope(x, 2, 1, 10000.0, RopePairing::interleaved);
    require(near(shifted.values()[0], std::cos(1.0)), "rope start offset applies to first row");
    // Pairing conventions disagree on a 4-wide head at position 1 (theta=100:
    // pair frequencies 1 and 0.1); {1,0,0,0} rotates into different slots.
    const numi::Tensor wide({1, 4}, {1, 0, 0, 0});
    const auto interleaved = numi::apply_rope(wide, 1, 1, 100.0, RopePairing::interleaved);
    require(near(interleaved.values()[0], std::cos(1.0)), "rope interleaved first");
    require(near(interleaved.values()[1], std::sin(1.0)), "rope interleaved second");
    require(near(interleaved.values()[2], 0.0), "rope interleaved third");
    const auto split = numi::apply_rope(wide, 1, 1, 100.0, RopePairing::split_half);
    require(near(split.values()[0], std::cos(1.0)), "rope split-half first");
    require(near(split.values()[1], 0.0), "rope split-half second");
    require(near(split.values()[2], std::sin(1.0)), "rope split-half third");
    require_throws<std::invalid_argument>(
        [] { (void)numi::apply_rope(numi::Tensor({1, 3}, {1, 2, 3}), 1, 0, 10000.0, RopePairing::interleaved); },
        "rope odd head_dim rejected");
    require_throws<std::invalid_argument>([&] { (void)numi::apply_rope(x, 2, 0, 0.0, RopePairing::interleaved); },
                                           "rope zero theta rejected");
    require_throws<std::invalid_argument>([&] { (void)numi::apply_rope(x, 0, 0, 10000.0, RopePairing::interleaved); },
                                           "rope zero sequence length rejected");
    require_throws<std::invalid_argument>([&] { (void)numi::apply_rope(x, 3, 0, 10000.0, RopePairing::interleaved); },
                                           "rope indivisible rows rejected");
    // Split-half second pair rotates at theta^(-1/2) = 0.1 for theta=100, head_dim=4.
    const auto split_second = numi::apply_rope(numi::Tensor({1, 4}, {0, 1, 0, 0}), 1, 1, 100.0, RopePairing::split_half);
    require(near(split_second.values()[1], std::cos(0.1)), "rope split-half second pair cosine");
    require(near(split_second.values()[3], std::sin(0.1)), "rope split-half second pair sine");
    require_throws<std::invalid_argument>(
        [&] {
            (void)numi::apply_rope(x, 2, std::numeric_limits<std::size_t>::max(), 10000.0, RopePairing::interleaved);
        },
        "rope start position overflow rejected");
}
void test_attention() {
    const numi::Tensor q({2, 2}, {1, 0, 0, 1});
    const numi::Tensor k({2, 2}, {1, 0, 0, 1});
    const numi::Tensor v({2, 2}, {10, 0, 0, 20});
    numi::AttentionOptions options;
    options.causal = false;
    const auto out = numi::attention(q, k, v, 2, options);
    // Row 0 scores: {1/sqrt(2), 0}; softmax weights from exp() directly.
    const double w0 = std::exp(1.0 / std::sqrt(2.0)) / (std::exp(1.0 / std::sqrt(2.0)) + 1.0);
    require(near(out.values()[0], w0 * 10.0, 1.0e-5), "attention row 0 weighted value");
    require(near(out.values()[1], (1.0 - w0) * 20.0, 1.0e-5), "attention row 0 second component");
    // Causal: row 0 cannot see key 1, so changing v row 1 leaves row 0 untouched.
    const numi::Tensor v_changed({2, 2}, {10, 0, 99, 99});
    const auto causal_out = numi::attention(q, k, v_changed, 2, {});
    require(near(causal_out.values()[0], 10.0), "causal row 0 sees only key 0");
    require(near(causal_out.values()[1], 0.0), "causal row 0 second component");
    // Incremental equivalence: last query alone with offset equals full row 2.
    const numi::Tensor q3({3, 2}, {1, 0, 0, 1, 1, 1});
    const numi::Tensor k3({3, 2}, {1, 0, 0, 1, 2, 0});
    const numi::Tensor v3({3, 2}, {10, 0, 0, 20, 5, 5});
    const auto full = numi::attention(q3, k3, v3, 2, {});
    numi::AttentionOptions incremental;
    incremental.query_position_offset = 2;
    const auto last_only = numi::attention(numi::Tensor({1, 2}, {1, 1}), k3, v3, 2, incremental);
    require(near(last_only.values()[0], full.values()[4]), "incremental query matches full row");
    require(near(last_only.values()[1], full.values()[5]), "incremental query matches full row second");
    // GQA: 2 query heads share 1 KV head; a single key row passes V through.
    const auto grouped = numi::attention(numi::Tensor({1, 4}, {1, 0, 0, 1}), numi::Tensor({1, 2}, {1, 1}),
                                         numi::Tensor({1, 2}, {4, 8}), 2, {});
    require(grouped.values() == std::vector<float>({4, 8, 4, 8}), "gqa broadcasts the kv head to both query heads");
    require_throws<std::invalid_argument>(
        [] { (void)numi::attention(numi::Tensor({1, 4}, {1, 0, 0, 1}), numi::Tensor({1, 6}, {1, 0, 0, 1, 0, 0}),
                                   numi::Tensor({1, 6}, {1, 0, 0, 1, 0, 0}), 2, {}); },
        "attention non-dividing head counts rejected");
    require_throws<std::invalid_argument>(
        [&] { (void)numi::attention(q, k, numi::Tensor({2, 4}, {1, 0, 0, 1, 0, 0, 0, 0}), 2, {}); },
        "attention mismatched v shape rejected");
    require_throws<std::invalid_argument>([&] { (void)numi::attention(q, k, v, 0, {}); },
                                           "attention zero head_dim rejected");
    // RoPE at position 0 is the identity: causal row 0 matches the unroped result.
    numi::AttentionOptions with_rope;
    with_rope.rope = numi::RopeConfig{10000.0, numi::RopePairing::interleaved};
    const auto roped = numi::attention(q, k, v, 2, with_rope);
    const auto plain_causal = numi::attention(q, k, v, 2, {});
    require(near(roped.values()[0], plain_causal.values()[0]), "attention rope row 0 unchanged");
    require(near(roped.values()[1], plain_causal.values()[1]), "attention rope row 0 second component");
    require(std::abs(roped.values()[2] - plain_causal.values()[2]) > 1.0e-3F, "attention rope rotates row 1");
    numi::AttentionOptions overflowing;
    overflowing.query_position_offset = std::numeric_limits<std::size_t>::max();
    require_throws<std::invalid_argument>([&] { (void)numi::attention(q, k, v, 2, overflowing); },
                                           "attention position offset overflow rejected");
}
void test_kv_cache() {
    numi::KvCache cache(2, 3);
    const numi::Tensor k_full({3, 2}, {1, 0, 0, 1, 2, 0});
    const numi::Tensor v_full({3, 2}, {10, 0, 0, 20, 5, 5});
    const numi::Tensor q_full({3, 2}, {1, 0, 0, 1, 1, 1});
    const auto full = numi::attention(q_full, k_full, v_full, 2, {});
    for (std::size_t pos = 0; pos < 3; ++pos) {
        const numi::Tensor key_row({1, 2}, {k_full.values()[pos * 2], k_full.values()[pos * 2 + 1]});
        const numi::Tensor value_row({1, 2}, {v_full.values()[pos * 2], v_full.values()[pos * 2 + 1]});
        cache.append(0, key_row, value_row);
        require(cache.length(0) == pos + 1, "kv cache length grows");
        numi::AttentionOptions options;
        options.query_position_offset = pos;
        const numi::Tensor query_row({1, 2}, {q_full.values()[pos * 2], q_full.values()[pos * 2 + 1]});
        const auto incremental = numi::attention(query_row, cache.keys(0), cache.values(0), 2, options);
        require(near(incremental.values()[0], full.values()[pos * 2]), "cached attention matches full row");
        require(near(incremental.values()[1], full.values()[pos * 2 + 1]), "cached attention second component");
    }
    require(cache.keys(0).shape() == std::vector<std::size_t>({3, 2}), "kv cache assembled shape");
    require_throws<std::invalid_argument>([&] { cache.append(0, numi::Tensor({1, 2}, {0, 0}), numi::Tensor({1, 2}, {0, 0})); },
                                           "kv cache capacity enforced");
    require_throws<std::invalid_argument>([&] { cache.append(2, numi::Tensor({1, 2}, {0, 0}), numi::Tensor({1, 2}, {0, 0})); },
                                           "kv cache layer out of range rejected");
    require_throws<std::invalid_argument>([] { numi::KvCache bad(0, 4); (void)bad; }, "kv cache zero layers rejected");
    require_throws<std::invalid_argument>(
        [] { numi::KvCache bad(std::numeric_limits<std::size_t>::max(), 4); (void)bad; },
        "kv cache huge layer count rejected as invalid_argument");
    require_throws<std::invalid_argument>(
        [] {
            numi::KvCache small_cache(1, 4);
            small_cache.append(0, numi::Tensor({1, 2}, {0, 0}), numi::Tensor({1, 2}, {0, 0}));
            small_cache.append(0, numi::Tensor({1, 3}, {0, 0, 0}), numi::Tensor({1, 3}, {0, 0, 0}));
        },
        "kv cache width change rejected");
    require_throws<std::invalid_argument>([&] { (void)cache.keys(1); }, "empty kv cache layer rejected");
    cache.reset();
    require(cache.length(0) == 0, "kv cache reset clears length");
}
void test_config() {
    tiny_config().validate();
    require(tiny_config().head_dim() == 4, "config head_dim derived");
    numi::ModelConfig heads = tiny_config();
    heads.num_attention_heads = 3;
    require_throws<std::invalid_argument>([&] { heads.validate(); }, "config hidden not divisible by heads rejected");
    numi::ModelConfig kv = tiny_config();
    kv.num_key_value_heads = 3;
    require_throws<std::invalid_argument>([&] { kv.validate(); }, "config kv heads must divide query heads");
    numi::ModelConfig odd = tiny_config();
    odd.hidden_size = 6;
    require_throws<std::invalid_argument>([&] { odd.validate(); }, "config odd head_dim rejected");
    numi::ModelConfig zero = tiny_config();
    zero.vocab_size = 0;
    require_throws<std::invalid_argument>([&] { zero.validate(); }, "config zero dimension rejected");
    numi::ModelConfig bad_epsilon = tiny_config();
    bad_epsilon.rms_epsilon = 0.0F;
    require_throws<std::invalid_argument>([&] { bad_epsilon.validate(); }, "config zero epsilon rejected");
    numi::ModelConfig bad_theta = tiny_config();
    bad_theta.rope_theta = -1.0;
    require_throws<std::invalid_argument>([&] { bad_theta.validate(); }, "config negative theta rejected");
    numi::ModelConfig overflowing = tiny_config();
    overflowing.vocab_size = std::numeric_limits<std::size_t>::max();
    overflowing.hidden_size = 2;
    overflowing.num_attention_heads = 1;
    overflowing.num_key_value_heads = 1;
    require_throws<std::invalid_argument>([&] { overflowing.validate(); }, "config dimension product overflow rejected");
}
void test_transformer_and_sampling() {
    const numi::Transformer model = tiny_transformer(true);
    const auto logits = model.forward({1, 2, 3});
    require(logits.shape() == std::vector<std::size_t>({3, 11}), "transformer logits shape");
    for (const float value : logits.values()) require(std::isfinite(value), "transformer logits finite");
    require(model.forward({1, 2, 3}).values() == logits.values(), "transformer forward is deterministic");
    require_throws<std::out_of_range>([&] { (void)model.forward({11}); }, "transformer token beyond vocab rejected");
    require_throws<std::invalid_argument>([&] { (void)model.forward({}); }, "transformer empty prompt rejected");
    const numi::Transformer untied = tiny_transformer(false);
    require(untied.forward({4}).shape() == std::vector<std::size_t>({1, 11}), "untied transformer logits shape");
    // Block-level shape validation.
    {
        numi::DecoderWeights bad = tiny_layer_weights(tiny_config(), 7);
        bad.wq = filled({4, 4}, 0.0F);
        require_throws<std::invalid_argument>(
            [&] { numi::DecoderBlock block(tiny_config(), std::move(bad)); (void)block; },
            "decoder block bad weight shape rejected");
    }
    // A malformed lm_head is rejected even when embeddings are tied.
    {
        numi::ModelConfig tied = tiny_config();
        numi::TransformerWeights weights{
            numi::Tensor::random_normal({tied.vocab_size, tied.hidden_size}, 0.1F, 1),
            {tiny_layer_weights(tied, 2), tiny_layer_weights(tied, 3)},
            filled({tied.hidden_size}, 1.0F),
            filled({2, 2}, 0.0F),
        };
        require_throws<std::invalid_argument>(
            [&] { numi::Transformer bad(tied, std::move(weights)); (void)bad; },
            "tied transformer with malformed lm_head rejected");
    }
    // Sampling.
    const numi::Tensor sample_logits({1, 4}, {0.1F, 2.0F, 2.0F, -1.0F});
    require(numi::greedy_token(sample_logits) == 1, "greedy takes first maximum");
    numi::SamplingOptions options;
    options.seed = 42;
    require(numi::sample_token(sample_logits, options) == numi::sample_token(sample_logits, options),
            "sampling deterministic for a seed");
    numi::SamplingOptions top1;
    top1.top_k = 1;
    top1.seed = 7;
    require(numi::sample_token(sample_logits, top1) == 1, "top_k=1 is greedy");
    numi::SamplingOptions cold;
    cold.temperature = 0.01F;
    cold.seed = 9;
    const numi::Tensor peaked({1, 4}, {0.1F, 2.0F, -1.0F, -2.0F});
    require(numi::sample_token(peaked, cold) == 1, "low temperature collapses to argmax");
    // Regression: extreme temperatures must not overflow the scaling.
    numi::SamplingOptions freezing;
    freezing.temperature = 1.0e-30F;
    freezing.seed = 3;
    require(numi::sample_token(peaked, freezing) == 1, "extreme low temperature samples argmax");
    // Nucleus truncation: top_p below the top probability keeps only the argmax.
    for (std::uint64_t seed = 0; seed < 5; ++seed) {
        numi::SamplingOptions nucleus;
        nucleus.top_p = 0.1F;
        nucleus.seed = seed;
        require(numi::sample_token(peaked, nucleus) == 1, "top_p truncation keeps only argmax");
    }
    require_throws<std::invalid_argument>([&] { (void)numi::greedy_generate(model, {}, 0, std::nullopt); },
                                           "generation rejects empty prompt");
    require_throws<std::invalid_argument>(
        [&] { numi::SamplingOptions bad; bad.temperature = 0.0F; (void)numi::sample_token(sample_logits, bad); },
        "zero temperature rejected");
    require_throws<std::invalid_argument>(
        [&] { numi::SamplingOptions bad; bad.top_k = 99; (void)numi::sample_token(sample_logits, bad); },
        "top_k beyond vocab rejected");
    require_throws<std::invalid_argument>(
        [&] { numi::SamplingOptions bad; bad.top_p = 1.5F; (void)numi::sample_token(sample_logits, bad); },
        "top_p above 1 rejected");
    // Generation with synthetic (untrained) weights: shape/determinism properties only.
    const auto generated = numi::greedy_generate(model, {1}, 3, std::nullopt);
    require(generated.size() == 3, "generation produces requested count");
    for (const std::size_t id : generated) require(id < 11, "generated ids within vocab");
    require(numi::greedy_generate(model, {1}, 3, std::nullopt) == generated, "generation deterministic");
    const auto stopped = numi::greedy_generate(model, {1}, 10, generated[0]);
    require(stopped.size() == 1 && stopped[0] == generated[0], "generation stops at eos");
}
void test_incremental_decoding() {
    const numi::Transformer model = tiny_transformer(true);
    const auto& config = model.config();
    const auto full = model.forward({1, 2, 3});

    numi::KvCache cache(config.num_layers, config.max_sequence_length);
    const auto prefilled = model.prefill({1, 2, 3}, cache);
    require(prefilled.shape() == full.shape(), "prefill logits shape matches full forward");
    for (std::size_t i = 0; i < full.values().size(); ++i)
        require(near(prefilled.values()[i], full.values()[i], 1.0e-4), "prefill logits match full forward");
    require(cache.length(0) == 3 && cache.length(1) == 3, "prefill fills every layer cache");

    // Incremental steps must reproduce the full forward of the extended sequences.
    const auto step1 = model.decode_token(4, 3, cache);
    const auto full4 = model.forward({1, 2, 3, 4});
    require(step1.shape() == std::vector<std::size_t>({1, 11}), "decode_token logits shape");
    for (std::size_t i = 0; i < 11; ++i)
        require(near(step1.values()[i], full4.values()[3 * 11 + i], 1.0e-4), "decode_token matches full forward");
    const auto step2 = model.decode_token(5, 4, cache);
    const auto full5 = model.forward({1, 2, 3, 4, 5});
    for (std::size_t i = 0; i < 11; ++i)
        require(near(step2.values()[i], full5.values()[4 * 11 + i], 1.0e-4), "second decode_token matches full forward");

    // Position continuity is enforced and a rejected call does not append.
    require_throws<std::invalid_argument>([&] { (void)model.decode_token(6, 9, cache); },
                                           "decode_token wrong position rejected");
    require(cache.length(0) == 5, "rejected decode_token did not append");
    require_throws<std::out_of_range>([&] { (void)model.decode_token(11, 5, cache); },
                                       "decode_token id beyond vocab rejected");
    require_throws<std::invalid_argument>([&] { (void)model.prefill({1}, cache); },
                                           "prefill into non-empty cache rejected");
    require_throws<std::invalid_argument>(
        [&] {
            numi::KvCache wrong_layers(1, config.max_sequence_length);
            (void)model.prefill({1}, wrong_layers);
        },
        "prefill with wrong cache layer count rejected");
    require_throws<std::invalid_argument>(
        [&] {
            numi::KvCache fresh(config.num_layers, config.max_sequence_length);
            (void)model.prefill({}, fresh);
        },
        "prefill empty prompt rejected");

    // Reset restores prefill equivalence.
    cache.reset();
    require(cache.length(0) == 0 && cache.length(1) == 0, "cache reset clears every layer");
    const auto reprefilled = model.prefill({1, 2, 3}, cache);
    require(reprefilled.values() == prefilled.values(), "prefill after reset reproduces logits");

    // Single-token prompt.
    numi::KvCache single_cache(config.num_layers, config.max_sequence_length);
    const auto single_prefill = model.prefill({7}, single_cache);
    const auto single_full = model.forward({7});
    for (std::size_t i = 0; i < single_full.values().size(); ++i)
        require(near(single_prefill.values()[i], single_full.values()[i], 1.0e-4), "single-token prefill matches full");

    // Cached generation must reproduce plain full-recompute greedy generation.
    const auto generated = numi::greedy_generate(model, {1, 2}, 5, std::nullopt);
    std::vector<std::size_t> reference_sequence{1, 2};
    std::vector<std::size_t> reference;
    for (int step = 0; step < 5; ++step) {
        const auto logits = model.forward(reference_sequence);
        const std::size_t offset = (reference_sequence.size() - 1) * config.vocab_size;
        const numi::Tensor last_row({1, config.vocab_size},
                                    std::vector<float>(logits.values().begin() + static_cast<std::ptrdiff_t>(offset),
                                                       logits.values().begin() +
                                                           static_cast<std::ptrdiff_t>(offset + config.vocab_size)));
        const std::size_t next = numi::greedy_token(last_row);
        reference.push_back(next);
        reference_sequence.push_back(next);
    }
    require(generated == reference, "cached generation matches full-recompute generation");

    // Context exhaustion: generation stops when the context is full.
    numi::ModelConfig short_config = tiny_config();
    short_config.max_sequence_length = 4;
    numi::TransformerWeights short_weights{
        numi::Tensor::random_normal({short_config.vocab_size, short_config.hidden_size}, 0.1F, 100),
        {tiny_layer_weights(short_config, 200), tiny_layer_weights(short_config, 210)},
        filled({short_config.hidden_size}, 1.0F),
        std::nullopt,
    };
    const numi::Transformer short_model(short_config, std::move(short_weights));
    const auto exhausted = numi::greedy_generate(short_model, {1, 2}, 10, std::nullopt);
    require(exhausted.size() == 3, "generation stops at context limit");
}
void test_reasoning_effort() {
    using numi::ReasoningEffort;
    const numi::Transformer model = tiny_transformer(true);

    // All five presets validate and are ordered by planned passes.
    for (const ReasoningEffort level :
         {ReasoningEffort::none, ReasoningEffort::low, ReasoningEffort::medium, ReasoningEffort::high,
          ReasoningEffort::max})
        numi::reasoning_config_for(level).validate();
    require(numi::reasoning_config_for(ReasoningEffort::none).max_passes == 1, "none preset is a single pass");
    require(!numi::reasoning_config_for(ReasoningEffort::none).verification_passes, "none preset has no verification");
    require(numi::reasoning_config_for(ReasoningEffort::low).max_passes <
                numi::reasoning_config_for(ReasoningEffort::medium).max_passes &&
            numi::reasoning_config_for(ReasoningEffort::medium).max_passes <
                numi::reasoning_config_for(ReasoningEffort::high).max_passes &&
            numi::reasoning_config_for(ReasoningEffort::high).max_passes <
                numi::reasoning_config_for(ReasoningEffort::max).max_passes,
            "effort presets increase pass budgets");

    // Invalid configurations.
    require_throws<std::invalid_argument>(
        [] {
            numi::ReasoningConfig bad = numi::reasoning_config_for(ReasoningEffort::none);
            bad.max_passes = 3;
            bad.validate();
        },
        "none with multiple passes rejected");
    require_throws<std::invalid_argument>(
        [] {
            numi::ReasoningConfig bad = numi::reasoning_config_for(ReasoningEffort::low);
            bad.max_passes = 1;
            bad.validate();
        },
        "verification with one pass rejected");
    require_throws<std::invalid_argument>(
        [] {
            numi::ReasoningConfig bad = numi::reasoning_config_for(ReasoningEffort::low);
            bad.max_internal_tokens = 0;
            bad.validate();
        },
        "zero internal budget rejected");
    require_throws<std::invalid_argument>(
        [] {
            numi::ReasoningConfig bad = numi::reasoning_config_for(ReasoningEffort::low);
            bad.max_passes = 0;
            bad.validate();
        },
        "zero pass budget rejected");

    // NONE: exactly the greedy answer, one pass, completed.
    numi::ReasoningOptions none_options;
    none_options.answer_length = 3;
    const auto none_result =
        numi::generate_with_effort(model, {1, 2}, numi::reasoning_config_for(ReasoningEffort::none), none_options);
    require(none_result.token_ids == numi::greedy_generate(model, {1, 2}, 3, std::nullopt),
            "effort none matches greedy generation");
    require(none_result.report.passes_used == 1, "effort none uses one pass");
    require(none_result.report.completed, "effort none completes");
    require(none_result.report.internal_tokens_generated == none_result.token_ids.size(),
            "effort none internal count equals answer");

    // LOW: verification passes run within budget, deterministic per seed.
    numi::ReasoningOptions low_options;
    low_options.answer_length = 3;
    low_options.seed = 11;
    const numi::ReasoningConfig low = numi::reasoning_config_for(ReasoningEffort::low);
    const auto low_result = numi::generate_with_effort(model, {1, 2}, low, low_options);
    require(low_result.report.requested == ReasoningEffort::low, "report records requested effort");
    require(low_result.report.passes_planned == 3, "low plans three passes");
    require(low_result.report.passes_used == 3, "low runs all planned passes");
    require(low_result.report.completed, "low completes within budget");
    require(low_result.report.internal_tokens_generated == 9, "low counts tokens across passes");
    require(numi::generate_with_effort(model, {1, 2}, low, low_options).token_ids == low_result.token_ids,
            "effort generation deterministic per seed");
    for (const std::size_t id : low_result.token_ids) require(id < 11, "effort tokens within vocab");

    // Budget enforcement: a budget fitting one pass exhausts before pass two.
    numi::ReasoningConfig tight = low;
    tight.max_internal_tokens = 3;
    const auto tight_result = numi::generate_with_effort(model, {1, 2}, tight, low_options);
    require(tight_result.report.passes_used == 1, "tight budget allows one pass");
    require(tight_result.report.budget_exhausted, "tight budget reports exhaustion");
    require(!tight_result.report.completed, "exhausted effort is not completed");
    require(tight_result.token_ids == none_result.token_ids, "budget fallback returns the greedy pass");

    // Cancellation before starting: no passes, no tokens, not completed.
    std::atomic<bool> cancelled{true};
    numi::ReasoningOptions cancel_options;
    cancel_options.answer_length = 3;
    cancel_options.cancellation = &cancelled;
    const auto cancelled_result =
        numi::generate_with_effort(model, {1, 2}, numi::reasoning_config_for(ReasoningEffort::high), cancel_options);
    require(cancelled_result.token_ids.empty(), "cancelled before start returns no tokens");
    require(cancelled_result.report.passes_used == 0, "cancelled before start runs no passes");
    require(cancelled_result.report.cancelled, "cancellation reported");
    require(!cancelled_result.report.completed, "cancelled effort is not completed");

    // EOS completes a pass under NONE.
    numi::ReasoningOptions eos_options;
    eos_options.answer_length = 8;
    eos_options.eos_token_id = none_result.token_ids[0];
    const auto eos_result =
        numi::generate_with_effort(model, {1, 2}, numi::reasoning_config_for(ReasoningEffort::none), eos_options);
    require(eos_result.token_ids.size() == 1 && eos_result.report.completed, "eos stops and completes effort none");

    // Invalid requests.
    require_throws<std::invalid_argument>(
        [&] {
            numi::ReasoningOptions bad;
            bad.answer_length = 0;
            (void)numi::generate_with_effort(model, {1, 2}, low, bad);
        },
        "zero answer length rejected");
    require_throws<std::invalid_argument>(
        [&] {
            numi::ReasoningOptions bad;
            bad.answer_length = 100000;
            (void)numi::generate_with_effort(model, {1, 2}, tight, bad);
        },
        "answer length beyond internal budget rejected");
    require_throws<std::invalid_argument>(
        [&] {
            numi::ReasoningOptions bad;
            bad.answer_length = 3;
            bad.sampling_temperature = 0.0F;
            (void)numi::generate_with_effort(model, {1, 2}, low, bad);
        },
        "zero sampling temperature rejected");
    require_throws<std::invalid_argument>(
        [&] { (void)numi::generate_with_effort(model, {}, low, low_options); }, "empty prompt rejected");
}
void test_sampled_generate() {
    const numi::Transformer model = tiny_transformer(true);
    const numi::ModelConfig& config = model.config();
    const std::size_t vocab = config.vocab_size;

    // Deterministic per seed.
    numi::SamplingOptions a;
    a.seed = 1;
    numi::SamplingOptions b;
    b.seed = 1;
    require(numi::generate(model, {1, 2}, 5, std::nullopt, a) ==
                numi::generate(model, {1, 2}, 5, std::nullopt, b),
            "sampled generation deterministic per seed");
    numi::SamplingOptions c;
    c.seed = 2;
    const auto ids = numi::generate(model, {1, 2}, 5, std::nullopt, c);
    require(ids.size() == 5, "sampled generation produces requested count");
    for (const std::size_t id : ids) require(id < vocab, "sampled ids within vocab");

    // EOS stop, deterministic: near-zero temperature collapses sampling to argmax,
    // so the first generated token equals the argmax we select as EOS.
    const auto eos_logits = model.forward({1});
    std::size_t argmax = 0;
    for (std::size_t i = 1; i < vocab; ++i)
        if (eos_logits.values()[i] > eos_logits.values()[argmax]) argmax = i;
    const std::size_t eos = argmax;
    numi::SamplingOptions cold;
    cold.temperature = 1.0e-30F;
    cold.seed = 0;
    const auto stopped = numi::generate(model, {1}, 10, eos, cold);
    require(stopped.size() == 1 && stopped[0] == eos, "sampled generation stops at eos");

    // top_k=1 behaves like greedy (only the argmax keeps probability).
    numi::SamplingOptions top1;
    top1.top_k = 1;
    top1.seed = 5;
    const auto tk = numi::generate(model, {1}, 4, std::nullopt, top1);
    const auto gr = numi::greedy_generate(model, {1}, 4, std::nullopt);
    require(tk == gr, "top_k=1 sampled matches greedy");

    // KV-cache generation matches full-recompute greedy simulation.
    const auto cached = numi::greedy_generate(model, {1, 2}, 5, std::nullopt);
    std::vector<std::size_t> reference_sequence{1, 2};
    std::vector<std::size_t> reference;
    for (int step = 0; step < 5; ++step) {
        const auto logits = model.forward(reference_sequence);
        const std::size_t offset = (reference_sequence.size() - 1) * config.vocab_size;
        const numi::Tensor last_row({1, config.vocab_size},
                                    std::vector<float>(logits.values().begin() +
                                                           static_cast<std::ptrdiff_t>(offset),
                                                       logits.values().begin() +
                                                           static_cast<std::ptrdiff_t>(offset +
                                                           config.vocab_size)));
        const std::size_t next = numi::greedy_token(last_row);
        reference.push_back(next);
        reference_sequence.push_back(next);
    }
    require(cached == reference, "cached sampled-capable generation matches full-recompute");

    // Empty prompt rejected.
    require_throws<std::invalid_argument>(
        [&] { (void)numi::generate(model, {}, 3, std::nullopt, numi::SamplingOptions{}); },
        "sampled generation rejects empty prompt");
}

void test_reasoning_majority_unanimous() {
    const numi::Transformer model = tiny_transformer(true);

    // Con temperatura cercana a cero, sample_token colapsa al argmax, por lo
    // que el pase greedo (0) y los pases sampleados (1, 2) producen todos el
    // mismo token: mayoría unánime.
    numi::ReasoningOptions options;
    options.answer_length = 3;
    options.seed = 42;
    options.sampling_temperature = 1.0e-30F;

    numi::ReasoningConfig low = numi::reasoning_config_for(numi::ReasoningEffort::low);
    const auto result = numi::generate_with_effort(model, {1, 2}, low, options);
    require(result.report.completed, "unanimous majority completes");
    require(result.report.passes_used == 3, "low uses all 3 passes");
    require(result.report.internal_tokens_generated == 9, "unanimous counts 3 passes x 3 tokens");

    const auto greedy = numi::greedy_generate(model, {1, 2}, 3, std::nullopt);
    require(result.token_ids == greedy, "unanimous majority equals greedy (all argmax)");

    // Reproducibilidad: misma configuracion y seed dan mismo resultado y metrica.
    const auto result2 = numi::generate_with_effort(model, {1, 2}, low, options);
    require(result2.token_ids == result.token_ids, "reasoning reproducible per seed");
    require(result2.report.internal_tokens_generated == result.report.internal_tokens_generated,
            "reasoning reproducible token count");
}

void test_reasoning_all_levels_reproducible() {
    const numi::Transformer model = tiny_transformer(true);
    const numi::ModelConfig& config = model.config();
    numi::ReasoningOptions options;
    options.answer_length = 2;
    options.seed = 7;
    options.sampling_temperature = 0.7F;

    for (const numi::ReasoningEffort level :
         {numi::ReasoningEffort::none, numi::ReasoningEffort::low,
          numi::ReasoningEffort::medium, numi::ReasoningEffort::high,
          numi::ReasoningEffort::max}) {
        numi::ReasoningConfig cfg = numi::reasoning_config_for(level);
        const auto r1 = numi::generate_with_effort(model, {1, 2}, cfg, options);
        const auto r2 = numi::generate_with_effort(model, {1, 2}, cfg, options);
        require(r1.token_ids == r2.token_ids, "all levels deterministic per seed");
        require(r1.report.passes_used == r2.report.passes_used, "all levels reproducible pass count");
        for (const std::size_t id : r1.token_ids) require(id < config.vocab_size, "reasoning tokens within vocab");
    }
}

void test_reasoning_extreme_seed() {
    const numi::Transformer model = tiny_transformer(true);
    numi::ReasoningOptions options;
    options.answer_length = 2;
    options.seed = std::numeric_limits<std::uint64_t>::max();
    options.sampling_temperature = 0.7F;

    numi::ReasoningConfig low = numi::reasoning_config_for(numi::ReasoningEffort::low);
    const auto r1 = numi::generate_with_effort(model, {1, 2}, low, options);
    const auto r2 = numi::generate_with_effort(model, {1, 2}, low, options);
    require(r1.token_ids == r2.token_ids, "extreme seed deterministic");
    require(!r1.token_ids.empty(), "extreme seed produces tokens");
}

void test_reasoning_exact_budget() {
    const numi::Transformer model = tiny_transformer(true);
    numi::ReasoningOptions options;
    options.answer_length = 2;
    options.seed = 5;
    options.sampling_temperature = 0.7F;

    // low: 3 pases x 2 tokens = 6 tokens internos exactamente.
    numi::ReasoningConfig exact = numi::reasoning_config_for(numi::ReasoningEffort::low);
    exact.max_internal_tokens = 6;
    const auto result = numi::generate_with_effort(model, {1, 2}, exact, options);
    require(result.report.completed, "exact budget completes all passes");
    require(result.report.passes_used == 3, "exact budget uses all passes");
    require(result.report.internal_tokens_generated == 6, "exact budget consumes all tokens");
    require(!result.report.budget_exhausted, "exact budget not exhausted");
}

void test_validation() {
    using numi::Tensor;
    require_throws<std::invalid_argument>([] { Tensor({}, {}); }, "empty shape rejected");
    require_throws<std::invalid_argument>([] { Tensor({2, 0}, {}); }, "zero dimension rejected");
    require_throws<std::invalid_argument>([] { Tensor({2, 2}, {1, 2, 3}); }, "size mismatch rejected");
    require_throws<std::invalid_argument>(
        [] { Tensor({1, 1}, {std::numeric_limits<float>::quiet_NaN()}); }, "NaN value rejected");
    require_throws<std::invalid_argument>(
        [] { Tensor({1, 1}, {std::numeric_limits<float>::infinity()}); }, "Inf value rejected");
    require_throws<std::overflow_error>(
        [] { (void)Tensor::zeros({std::numeric_limits<std::size_t>::max()}); }, "huge zeros rejected before allocation");
    require_throws<std::overflow_error>(
        [] { (void)Tensor::zeros({std::numeric_limits<std::size_t>::max(), 2}); }, "overflowing shape rejected");
    const Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
    require_throws<std::out_of_range>([&] { (void)a.at(2, 0); }, "at row out of range");
    require_throws<std::out_of_range>([&] { (void)a.at(0, 3); }, "at column out of range");
    require_throws<std::invalid_argument>([&] { (void)a.matmul(Tensor({2, 2}, {1, 2, 3, 4})); },
                                           "incompatible matmul rejected");
    require_throws<std::invalid_argument>([&] { (void)a.add(Tensor({3, 2}, {1, 2, 3, 4, 5, 6})); },
                                           "mismatched add shapes rejected");
    require_throws<std::invalid_argument>([&] { (void)a.rms_norm(0.0F); }, "zero epsilon rejected");
    require_throws<std::invalid_argument>([&] { (void)a.rms_norm(-1.0F); }, "negative epsilon rejected");
    require_throws<std::invalid_argument>(
        [&] { (void)a.rms_norm(std::numeric_limits<float>::quiet_NaN()); }, "NaN epsilon rejected");
    require_throws<std::invalid_argument>([] { (void)Tensor::random_normal({1, 1}, 0.0F, 1); },
                                           "zero stddev rejected");
    require_throws<std::invalid_argument>(
        [] { (void)Tensor::random_normal({1, 1}, std::numeric_limits<float>::infinity(), 1); },
        "infinite stddev rejected");
    const auto zeros = Tensor::zeros({2, 3});
    require(zeros.size() == 6, "zeros size");
    for (const float value : zeros.values()) require(value == 0.0F, "zeros are zero");
    // 1x1 matmul identity edge case.
    const Tensor one({1, 1}, {7.0F});
    require(near(one.matmul(one).values()[0], 49.0), "1x1 matmul value");
    // Moved-from Tensor: computations reject it, assignment restores it.
    Tensor moved_from({1, 2}, {1.0F, 2.0F});
    Tensor moved_to = std::move(moved_from);
    require(moved_to.size() == 2, "move transfers storage");
    require_throws<std::invalid_argument>([&] { (void)moved_from.rms_norm(); }, "rms_norm rejects moved-from");
    require_throws<std::invalid_argument>([&] { (void)moved_from.matmul(moved_to); }, "matmul rejects moved-from");
    require_throws<std::out_of_range>([&] { (void)moved_from.at(0, 0); }, "at rejects moved-from");
    moved_from = Tensor({1, 1}, {3.0F});
    require(near(moved_from.values()[0], 3.0), "assignment restores moved-from tensor");
}
}
int main() {
    try {
        test_seeded_initialization(); test_matmul(); test_rms_norm(); test_add();
        test_transpose_multiply_silu(); test_softmax(); test_rope(); test_attention();
        test_kv_cache(); test_config(); test_transformer_and_sampling(); test_incremental_decoding();
        test_sampled_generate(); test_reasoning_effort(); test_reasoning_majority_unanimous();
        test_reasoning_all_levels_reproducible(); test_reasoning_extreme_seed();
        test_reasoning_exact_budget(); test_validation();
    }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return EXIT_FAILURE; }
    std::cout << "Numi-BOLT core tests passed\n";
    return EXIT_SUCCESS;
}
