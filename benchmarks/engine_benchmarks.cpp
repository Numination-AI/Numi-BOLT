// Reproducible Numi-BOLT performance benchmarks.
//
// Prints measured wall-clock timings for the core kernels and an end-to-end
// generation pass. No results are asserted; this is a measurement tool, not
// a test. Compile and run:
//
//   g++ -std=c++20 -O2 -I include -I tokenizer
//   src/tensor.cpp src/rope.cpp src/attention.cpp src/kv_cache.cpp
//   src/config.cpp src/transformer.cpp src/sampling.cpp src/reasoning.cpp
//   src/weight_loader.cpp src/inference.cpp benchmarks/engine_benchmarks.cpp
//   -o engine_benchmarks && ./engine_benchmarks

#include "numi/attention.hpp"
#include "numi/inference.hpp"
#include "numi/kv_cache.hpp"
#include "numi/rope.hpp"
#include "numi/sampling.hpp"
#include "numi/tensor.hpp"
#include "numi/transformer.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace numi {

namespace {

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

template <typename Fn>
Seconds timed(Fn&& fn) {
    auto t0 = Clock::now();
    fn();
    auto t1 = Clock::now();
    return Seconds(t1 - t0);
}

ModelConfig tiny_config() {
    ModelConfig config;
    config.vocab_size = 11;
    config.hidden_size = 16;
    config.intermediate_size = 32;
    config.num_layers = 2;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 2;
    config.max_sequence_length = 64;
    config.tie_word_embeddings = true;
    return config;
}

DecoderWeights tiny_layer_weights(const ModelConfig& config, std::uint64_t seed) {
    const std::size_t hidden = config.hidden_size;
    const std::size_t kv_width = config.num_key_value_heads * config.head_dim();
    return DecoderWeights{
        Tensor({hidden}, std::vector<float>(hidden, 1.0F)),
        Tensor::random_normal({hidden, hidden}, 0.1F, seed),
        Tensor::random_normal({hidden, kv_width}, 0.1F, seed + 1),
        Tensor::random_normal({hidden, kv_width}, 0.1F, seed + 2),
        Tensor::random_normal({hidden, hidden}, 0.1F, seed + 3),
        Tensor({hidden}, std::vector<float>(hidden, 1.0F)),
        Tensor::random_normal({hidden, config.intermediate_size}, 0.1F, seed + 4),
        Tensor::random_normal({hidden, config.intermediate_size}, 0.1F, seed + 5),
        Tensor::random_normal({config.intermediate_size, hidden}, 0.1F, seed + 6),
    };
}

Transformer tiny_transformer() {
    const ModelConfig config = tiny_config();
    std::vector<DecoderWeights> layers;
    for (std::size_t layer = 0; layer < config.num_layers; ++layer)
        layers.push_back(tiny_layer_weights(config, 200 + 10 * layer));
    TransformerWeights weights{
        Tensor::random_normal({config.vocab_size, config.hidden_size}, 0.1F, 100),
        std::move(layers),
        Tensor({config.hidden_size}, std::vector<float>(config.hidden_size, 1.0F)),
        std::nullopt,
    };
    return Transformer(config, std::move(weights));
}

double checksum(const Tensor& t) {
    double sum = 0.0;
    for (const float value : t.values()) sum += static_cast<double>(value);
    return sum;
}

} // namespace

} // namespace numi

int main() {
    using numi::AttentionOptions;
    using numi::GenerationConfig;
    using numi::Model;
    using numi::ModelConfig;
    using numi::RopeConfig;
    using numi::RopePairing;
    using numi::SamplingOptions;
    using numi::Tensor;
    using numi::Transformer;
    using numi::checksum;
    using numi::timed;
    using numi::tiny_transformer;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Numi-BOLT benchmarks (wall clock, -O2)\n\n";

    volatile double sink = 0.0;

    // ---- Matmul ----
    {
        const std::size_t n = 512;
        const Tensor a = Tensor::random_normal({n, n}, 0.1F, 1);
        const Tensor b = Tensor::random_normal({n, n}, 0.1F, 2);
        const auto t = timed([&] {
            const Tensor c = a.matmul(b);
            sink += numi::checksum(c);
        });
        const double flops = 2.0 * n * n * n;
        std::cout << "matmul " << n << "x" << n << "x" << n
                  << ": " << t.count() << " s  (" << (flops / t.count() / 1e9) << " GFLOP/s)\n";
    }

    // ---- RMSNorm ----
    {
        const std::size_t rows = 1024, width = 256;
        const Tensor x = Tensor::random_normal({rows, width}, 1.0F, 3);
        const auto t = timed([&] {
            const Tensor y = x.rms_norm();
            sink += numi::checksum(y);
        });
        std::cout << "rms_norm " << rows << "x" << width << ": " << t.count() << " s\n";
    }

    // ---- Softmax ----
    {
        const std::size_t rows = 1024, width = 256;
        const Tensor x = Tensor::random_normal({rows, width}, 1.0F, 4);
        const auto t = timed([&] {
            const Tensor y = x.softmax();
            sink += numi::checksum(y);
        });
        std::cout << "softmax " << rows << "x" << width << ": " << t.count() << " s\n";
    }

    // ---- RoPE ----
    {
        const std::size_t seq = 256, head_dim = 64;
        const Tensor x = Tensor::random_normal({seq, head_dim}, 1.0F, 5);
        const auto t = timed([&] {
            const Tensor y = numi::apply_rope(x, seq, 0, 10000.0, RopePairing::interleaved);
            sink += numi::checksum(y);
        });
        std::cout << "rope " << seq << "x" << head_dim << " interleaved: " << t.count() << " s\n";
    }

    // ---- Attention (full sequence, GQA) ----
    {
        const std::size_t seq = 128, q_heads = 4, head_dim = 32;
        const std::size_t q_width = q_heads * head_dim;
        const std::size_t kv_heads = 2;
        const std::size_t kv_width = kv_heads * head_dim;
        const Tensor q = Tensor::random_normal({seq, q_width}, 0.1F, 6);
        const Tensor k = Tensor::random_normal({seq, kv_width}, 0.1F, 7);
        const Tensor v = Tensor::random_normal({seq, kv_width}, 0.1F, 8);
        AttentionOptions options;
        options.rope = RopeConfig{10000.0, RopePairing::interleaved};
        const auto t = timed([&] {
            const Tensor y = numi::attention(q, k, v, head_dim, options);
            sink += numi::checksum(y);
        });
        std::cout << "attention seq=" << seq << " qheads=" << q_heads << " kvheads=" << kv_heads
                  << " head_dim=" << head_dim << ": " << t.count() << " s\n";
    }

    // ---- KV Cache append + assemble ----
    {
        numi::KvCache cache(4, 512);
        const std::size_t width = 64;
        const auto t = timed([&] {
            for (std::size_t pos = 0; pos < 256; ++pos)
                for (std::size_t layer = 0; layer < 4; ++layer) {
                    const Tensor row({1, width}, std::vector<float>(width, 0.5F));
                    cache.append(layer, row, row);
                }
            for (std::size_t layer = 0; layer < 4; ++layer) {
                sink += numi::checksum(cache.keys(layer));
                sink += numi::checksum(cache.values(layer));
            }
        });
        std::cout << "kv_cache 4 layers x 256 appends x width=" << width
                  << ": " << t.count() << " s\n";
    }

    // ---- Transformer full forward ----
    {
        const Transformer model = tiny_transformer();
        const std::vector<std::size_t> prompt(32, 1);
        const auto t = timed([&] {
            const Tensor y = model.forward(prompt);
            sink += numi::checksum(y);
        });
        std::cout << "transformer forward seq=" << prompt.size()
                  << " layers=2 hidden=16: " << t.count() << " s\n";
    }

    // ---- Generation with KV cache ----
    {
        const Transformer model = tiny_transformer();
        const auto t = timed([&] {
            const auto ids = numi::generate(model, {1, 2, 3}, 32, std::nullopt,
                                            SamplingOptions{});
            sink += static_cast<double>(ids.size());
        });
        std::cout << "generation 32 tokens (KV cache): " << t.count()
                  << " s  (" << (32.0 / t.count()) << " tokens/s)\n";
    }

    std::cout << "\nsink=" << sink << " (prevents dead-code elimination)\n";
    std::cout << "All benchmarks finished.\n";
    return 0;
}
