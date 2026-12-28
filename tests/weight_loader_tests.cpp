#include "numi/weight_loader.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAILED: " << message << '\n'; std::exit(EXIT_FAILURE); }
}

template <typename Fn>
void require_load_error(Fn&& fn, numi::LoadErrorKind kind, const char* message) {
    bool matched = false;
    try {
        fn();
    } catch (const numi::WeightLoadError& error) {
        matched = error.kind() == kind;
    }
    require(matched, message);
}

std::filesystem::path fixture_dir() {
    return std::filesystem::temp_directory_path() / "numi_weight_loader_fixtures";
}

void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}
void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}
void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value));
    out.push_back(static_cast<std::uint8_t>(value >> 8));
}

std::vector<std::uint8_t> f32_bytes(const std::vector<float>& values) {
    std::vector<std::uint8_t> out;
    for (const float value : values) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        append_u32_le(out, bits);
    }
    return out;
}

struct FixtureTensor {
    std::string name;
    std::string dtype;
    std::vector<std::size_t> shape;
    std::vector<std::uint8_t> data;
};

// Assembles a SafeTensors file: header length + JSON header + raw data.
std::vector<std::uint8_t> make_bytes(const std::vector<FixtureTensor>& tensors, bool with_metadata = false) {
    std::string header = "{";
    bool first = true;
    std::size_t offset = 0;
    std::vector<std::uint8_t> data;
    const auto entry = [&header, &first](const std::string& text) {
        if (!first) header += ",";
        first = false;
        header += text;
    };
    if (with_metadata) entry("\"__metadata__\":{\"format\":\"pt\"}");
    for (const FixtureTensor& tensor : tensors) {
        std::string shape;
        for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
            if (i != 0) shape += ",";
            shape += std::to_string(tensor.shape[i]);
        }
        const std::size_t end = offset + tensor.data.size();
        entry("\"" + tensor.name + "\":{\"dtype\":\"" + tensor.dtype + "\",\"shape\":[" + shape +
              "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}");
        data.insert(data.end(), tensor.data.begin(), tensor.data.end());
        offset = end;
    }
    header += "}";
    std::vector<std::uint8_t> bytes;
    append_u64_le(bytes, header.size());
    bytes.insert(bytes.end(), header.begin(), header.end());
    bytes.insert(bytes.end(), data.begin(), data.end());
    return bytes;
}

std::filesystem::path write_bytes(const std::string& filename, const std::vector<std::uint8_t>& bytes) {
    const std::filesystem::path path = fixture_dir() / filename;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return path;
}

numi::Tensor filled(std::vector<std::size_t> shape, float value) {
    std::size_t count = 1;
    for (const std::size_t dim : shape) count *= dim;
    return numi::Tensor(std::move(shape), std::vector<float>(count, value));
}

numi::ModelConfig tiny_config(bool tied) {
    numi::ModelConfig config;
    config.vocab_size = 11;
    config.hidden_size = 8;
    config.intermediate_size = 16;
    config.num_layers = 2;
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.max_sequence_length = 16;
    config.tie_word_embeddings = tied;
    return config;
}

struct ModelTensors {
    numi::Tensor embedding;
    std::vector<numi::DecoderWeights> layers;
    numi::Tensor final_norm;
    numi::Tensor lm_head;
};

ModelTensors make_model_tensors() {
    const numi::ModelConfig config = tiny_config(true);
    const std::size_t hidden = config.hidden_size;
    const std::size_t kv_width = config.num_key_value_heads * config.head_dim();
    ModelTensors tensors{
        numi::Tensor::random_normal({config.vocab_size, hidden}, 0.1F, 100),
        {},
        filled({hidden}, 1.0F),
        numi::Tensor::random_normal({hidden, config.vocab_size}, 0.1F, 300),
    };
    for (std::size_t layer = 0; layer < config.num_layers; ++layer) {
        const std::uint64_t seed = 200 + 10 * layer;
        const float norm = 1.0F + 0.1F * static_cast<float>(layer);
        tensors.layers.push_back(numi::DecoderWeights{
            filled({hidden}, norm),
            numi::Tensor::random_normal({hidden, hidden}, 0.1F, seed),
            numi::Tensor::random_normal({hidden, kv_width}, 0.1F, seed + 1),
            numi::Tensor::random_normal({hidden, kv_width}, 0.1F, seed + 2),
            numi::Tensor::random_normal({hidden, hidden}, 0.1F, seed + 3),
            filled({hidden}, norm),
            numi::Tensor::random_normal({hidden, config.intermediate_size}, 0.1F, seed + 4),
            numi::Tensor::random_normal({hidden, config.intermediate_size}, 0.1F, seed + 5),
            numi::Tensor::random_normal({config.intermediate_size, hidden}, 0.1F, seed + 6),
        });
    }
    return tensors;
}

void add_tensor(std::vector<FixtureTensor>& out, const std::string& name, const numi::Tensor& tensor,
                bool stored_transposed) {
    const numi::Tensor stored = stored_transposed && tensor.rank() == 2 ? tensor.transpose() : tensor;
    out.push_back(FixtureTensor{name, "F32", stored.shape(), f32_bytes(stored.values())});
}

std::vector<FixtureTensor> model_fixture(const ModelTensors& tensors, bool tied, bool stored_transposed,
                                         bool omit_layer1_wv = false, bool add_unexpected = false,
                                         bool perturb_gate = false) {
    std::vector<FixtureTensor> out;
    const std::string prefix = "layers.";
    add_tensor(out, "embedding.weight", tensors.embedding, stored_transposed);
    for (std::size_t layer = 0; layer < tensors.layers.size(); ++layer) {
        const numi::DecoderWeights& w = tensors.layers[layer];
        const std::string base = prefix + std::to_string(layer) + ".";
        add_tensor(out, base + "attention_norm.weight", w.attention_norm_weight, stored_transposed);
        add_tensor(out, base + "wq.weight", w.wq, stored_transposed);
        add_tensor(out, base + "wk.weight", w.wk, stored_transposed);
        if (!(omit_layer1_wv && layer == 1)) add_tensor(out, base + "wv.weight", w.wv, stored_transposed);
        add_tensor(out, base + "wo.weight", w.wo, stored_transposed);
        add_tensor(out, base + "ffn_norm.weight", w.ffn_norm_weight, stored_transposed);
        numi::Tensor gate = w.w_gate;
        if (perturb_gate && layer == 0) {
            std::vector<float> values = gate.values();
            for (float& value : values) value += 0.5F;
            gate = numi::Tensor(gate.shape(), std::move(values));
        }
        add_tensor(out, base + "w_gate.weight", gate, stored_transposed);
        add_tensor(out, base + "w_up.weight", w.w_up, stored_transposed);
        add_tensor(out, base + "w_down.weight", w.w_down, stored_transposed);
    }
    add_tensor(out, "final_norm.weight", tensors.final_norm, stored_transposed);
    if (!tied) add_tensor(out, "lm_head.weight", tensors.lm_head, stored_transposed);
    if (add_unexpected) out.push_back(FixtureTensor{"junk.weight", "F32", {1}, f32_bytes({1.0F})});
    return out;
}

numi::Transformer direct_model(const ModelTensors& tensors, bool tied) {
    const numi::ModelConfig config = tiny_config(tied);
    numi::TransformerWeights weights{tensors.embedding, tensors.layers, tensors.final_norm,
                                     tied ? std::nullopt : std::optional<numi::Tensor>(tensors.lm_head)};
    return numi::Transformer(config, std::move(weights));
}

void test_basic_reading() {
    const std::vector<FixtureTensor> tensors = {
        {"a", "F32", {2, 2}, f32_bytes({1, -2, 3.5F, 0})},
        {"b", "F32", {3}, f32_bytes({10, 20, 30})},
    };
    const auto path = write_bytes("basic.safetensors", make_bytes(tensors, true));
    const numi::WeightFile file = numi::WeightFile::open(path);
    require(file.format() == numi::WeightFormat::safetensors, "format detected");
    require(file.descriptors().size() == 2, "metadata entry is not a tensor");
    require(file.descriptors()[0].name == "a", "descriptor name");
    require(file.descriptors()[0].shape == std::vector<std::size_t>({2, 2}), "descriptor shape");
    require(file.descriptors()[0].element_count == 4, "descriptor element count");
    require(file.descriptors()[0].byte_size == 16, "descriptor byte size");
    require(file.tensor("a").values() == std::vector<float>({1, -2, 3.5F, 0}), "f32 values round-trip");
    require(file.tensor("b").values() == std::vector<float>({10, 20, 30}), "second tensor values");
    require(file.contains("a") && !file.contains("c"), "contains");
    require_load_error([&] { (void)file.tensor("missing"); }, numi::LoadErrorKind::missing_weight,
                       "unknown tensor name is missing_weight");
}

void test_dtype_conversion() {
    std::vector<std::uint8_t> f16;
    for (const std::uint16_t bits : {std::uint16_t{0x3C00}, std::uint16_t{0xC000}, std::uint16_t{0x0001}})
        append_u16_le(f16, bits);
    std::vector<std::uint8_t> bf16;
    append_u16_le(bf16, 0x3F80);
    append_u16_le(bf16, 0xBF80);
    std::vector<std::uint8_t> f64;
    for (const double value : {1.5, -0.25}) {
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        append_u64_le(f64, bits);
    }
    std::vector<std::uint8_t> inf16;
    append_u16_le(inf16, 0x7C00);
    const std::vector<FixtureTensor> tensors = {
        {"half", "F16", {3}, f16},
        {"bf", "BF16", {2}, bf16},
        {"dbl", "F64", {2}, f64},
        {"ints", "I64", {1}, std::vector<std::uint8_t>(8, 0)},
        {"inf", "F16", {1}, inf16},
        {"nan", "F32", {1}, f32_bytes({std::numeric_limits<float>::quiet_NaN()})},
    };
    const auto path = write_bytes("dtypes.safetensors", make_bytes(tensors));
    const numi::WeightFile file = numi::WeightFile::open(path);
    const auto half = file.tensor("half").values();
    require(half[0] == 1.0F && half[1] == -2.0F, "f16 normal values");
    require(std::abs(half[2] - 5.9604645e-8F) < 1.0e-12F, "f16 subnormal value");
    require(file.tensor("bf").values() == std::vector<float>({1.0F, -1.0F}), "bf16 values");
    require(file.tensor("dbl").values() == std::vector<float>({1.5F, -0.25F}), "f64 values");
    require_load_error([&] { (void)file.tensor("ints"); }, numi::LoadErrorKind::unsupported_dtype,
                       "integer dtype does not convert");
    require_load_error([&] { (void)file.tensor("inf"); }, numi::LoadErrorKind::invalid_tensor,
                       "infinite value rejected at conversion");
    require_load_error([&] { (void)file.tensor("nan"); }, numi::LoadErrorKind::invalid_tensor,
                       "NaN value rejected at conversion");
    const auto unknown_path = write_bytes("unknown_dtype.safetensors",
                                          make_bytes({FixtureTensor{"x", "F8_E4M3", {1}, {0}}}));
    require_load_error([&] { (void)numi::WeightFile::open(unknown_path); }, numi::LoadErrorKind::unsupported_dtype,
                       "unknown dtype string rejected at open");
}

void test_corrupt_files() {
    const std::vector<FixtureTensor> one = {{"a", "F32", {2}, f32_bytes({1, 2})}};
    const std::vector<std::uint8_t> valid = make_bytes(one);

    require_load_error([&] { (void)numi::WeightFile::open(fixture_dir() / "does_not_exist.safetensors"); },
                       numi::LoadErrorKind::file_not_found, "missing file is file_not_found");

    const auto empty = write_bytes("empty.bin", {});
    require_load_error([&] { (void)numi::WeightFile::open(empty); }, numi::LoadErrorKind::unsupported_format,
                       "empty file is unsupported");

    std::vector<std::uint8_t> truncated = valid;
    truncated.resize(valid.size() - 3);
    require_load_error([&] { (void)numi::WeightFile::open(write_bytes("truncated.safetensors", truncated)); },
                       numi::LoadErrorKind::invalid_offset, "truncated data detected");

    std::vector<std::uint8_t> bad_length = valid;
    bad_length[0] = 0xFF;
    bad_length[1] = 0xFF;
    require_load_error([&] { (void)numi::WeightFile::open(write_bytes("bad_length.safetensors", bad_length)); },
                       numi::LoadErrorKind::unsupported_format, "absurd header length is not a recognized format");
    require_load_error(
        [&] { (void)numi::WeightFile::open(write_bytes("bad_length2.safetensors", bad_length),
                                           numi::WeightFormat::safetensors); },
        numi::LoadErrorKind::corrupt_file, "explicit safetensors rejects absurd header length as corrupt");

    const auto bad_json = write_bytes("bad_json.safetensors",
                                      [] {
                                          std::vector<std::uint8_t> bytes;
                                          append_u64_le(bytes, 10);
                                          const std::string header = "{not json!";
                                          bytes.insert(bytes.end(), header.begin(), header.end());
                                          return bytes;
                                      }());
    require_load_error([&] { (void)numi::WeightFile::open(bad_json); }, numi::LoadErrorKind::invalid_header,
                       "malformed JSON header rejected");

    const auto duplicate = write_bytes("duplicate.safetensors",
                                       [] {
                                           std::vector<std::uint8_t> bytes;
                                           const std::string header =
                                               "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
                                               "\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
                                           append_u64_le(bytes, header.size());
                                           bytes.insert(bytes.end(), header.begin(), header.end());
                                           const auto data = f32_bytes({1.0F});
                                           bytes.insert(bytes.end(), data.begin(), data.end());
                                           return bytes;
                                       }());
    require_load_error([&] { (void)numi::WeightFile::open(duplicate); }, numi::LoadErrorKind::invalid_header,
                       "duplicate tensor name rejected");

    const auto overlapping = write_bytes("overlap.safetensors",
                                         [] {
                                             std::vector<std::uint8_t> bytes;
                                             const std::string header =
                                                 "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
                                                 "\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
                                             append_u64_le(bytes, header.size());
                                             bytes.insert(bytes.end(), header.begin(), header.end());
                                             const auto data = f32_bytes({1.0F});
                                             bytes.insert(bytes.end(), data.begin(), data.end());
                                             return bytes;
                                         }());
    require_load_error([&] { (void)numi::WeightFile::open(overlapping); }, numi::LoadErrorKind::corrupt_file,
                       "overlapping tensor data rejected");

    const auto zero_dim = write_bytes("zero_dim.safetensors",
                                      make_bytes({FixtureTensor{"z", "F32", {0}, {}}}));
    const numi::WeightFile zero_file = numi::WeightFile::open(zero_dim);
    require(zero_file.descriptors()[0].element_count == 0, "zero-size descriptor parses");
    require_load_error([&] { (void)zero_file.tensor("z"); }, numi::LoadErrorKind::invalid_shape,
                       "zero-size tensor cannot convert");

    const auto valid_path = write_bytes("valid.safetensors", valid);
    numi::LoadOptions tiny_header;
    tiny_header.max_header_bytes = 4;
    require_load_error([&] { (void)numi::WeightFile::open(valid_path, tiny_header); },
                       numi::LoadErrorKind::invalid_header, "header size limit enforced");
    const auto plain = write_bytes("plain.txt", {'h', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd'});
    require_load_error([&] { (void)numi::WeightFile::open(plain, numi::WeightFormat::safetensors); },
                       numi::LoadErrorKind::invalid_header, "explicit format still validates content");
}

void test_model_building() {
    const ModelTensors tensors = make_model_tensors();

    // Tied: loaded model must reproduce the directly constructed model exactly.
    const auto tied_path = write_bytes("model_tied.safetensors", make_bytes(model_fixture(tensors, true, false)));
    const auto [loaded_tied, report] = numi::load_model(tied_path, tiny_config(true));
    require(report.tensor_count > 0 && report.file_bytes == std::filesystem::file_size(tied_path),
            "load report counts");
    require(report.elapsed_seconds >= 0.0, "load report timing measured");
    const numi::Transformer direct_tied = direct_model(tensors, true);
    require(loaded_tied.forward({1, 2, 3}).values() == direct_tied.forward({1, 2, 3}).values(),
            "loaded tied model matches direct model");

    // Untied with stored lm_head.
    const auto untied_path =
        write_bytes("model_untied.safetensors", make_bytes(model_fixture(tensors, false, false)));
    const numi::Transformer loaded_untied = numi::load_model(untied_path, tiny_config(false)).first;
    const numi::Transformer direct_untied = direct_model(tensors, false);
    require(loaded_untied.forward({4, 5}).values() == direct_untied.forward({4, 5}).values(),
            "loaded untied model matches direct model");

    // Sensitivity: perturbing w_gate changes the output (placement is real).
    const auto perturbed_path = write_bytes(
        "model_perturbed.safetensors", make_bytes(model_fixture(tensors, true, false, false, false, true)));
    const numi::Transformer perturbed = numi::load_model(perturbed_path, tiny_config(true)).first;
    require(perturbed.forward({1, 2, 3}).values() != loaded_tied.forward({1, 2, 3}).values(),
            "changing a loaded weight changes the output");

    // Stored-transposed matrices load identically under the explicit option.
    const auto transposed_path =
        write_bytes("model_transposed.safetensors", make_bytes(model_fixture(tensors, true, true)));
    numi::LoadOptions transpose_options;
    transpose_options.transposed_matrices = true;
    const numi::Transformer loaded_transposed =
        numi::load_model(transposed_path, tiny_config(true), {}, transpose_options).first;
    require(loaded_transposed.forward({1, 2, 3}).values() == direct_tied.forward({1, 2, 3}).values(),
            "transposed storage loads to the same model");

    // Missing weight (layer 1 wv omitted).
    const auto missing_path =
        write_bytes("model_missing.safetensors", make_bytes(model_fixture(tensors, true, false, true)));
    require_load_error([&] { (void)numi::load_model(missing_path, tiny_config(true)); },
                       numi::LoadErrorKind::missing_weight, "missing layer weight rejected");

    // Unexpected tensor is an error, never silently dropped.
    const auto extra_path =
        write_bytes("model_extra.safetensors", make_bytes(model_fixture(tensors, true, false, false, true)));
    require_load_error([&] { (void)numi::load_model(extra_path, tiny_config(true)); },
                       numi::LoadErrorKind::unexpected_weight, "unexpected tensor rejected");

    // Untied config without lm_head tensor.
    const auto no_head_path =
        write_bytes("model_no_head.safetensors", make_bytes(model_fixture(tensors, true, false)));
    require_load_error([&] { (void)numi::load_model(no_head_path, tiny_config(false)); },
                       numi::LoadErrorKind::missing_weight, "untied model requires lm_head");

    // Tied config with a present lm_head: refused rather than discarded.
    const auto tied_with_head_path =
        write_bytes("model_tied_head.safetensors", make_bytes(model_fixture(tensors, false, false)));
    require_load_error([&] { (void)numi::load_model(tied_with_head_path, tiny_config(true)); },
                       numi::LoadErrorKind::shape_mismatch, "tied model refuse a stray lm_head");
}

} // namespace

int main() {
    try {
        std::filesystem::remove_all(fixture_dir());
        std::filesystem::create_directories(fixture_dir());
        test_basic_reading();
        test_dtype_conversion();
        test_corrupt_files();
        test_model_building();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "Numi-BOLT weight loader tests passed\n";
    return EXIT_SUCCESS;
}
