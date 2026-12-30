#include "numi/config_io.hpp"

#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>

namespace numi {
namespace {

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open model config: " + path.string());
    std::ostringstream contents;
    contents << input.rdbuf();
    if (!input.good() && !input.eof())
        throw std::runtime_error("cannot read model config: " + path.string());
    return contents.str();
}

std::string string_field(const std::string& json, const std::string& key) {
    const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*\\\"([^\\\"]*)\\\"");
    std::smatch match;
    if (!std::regex_search(json, match, pattern))
        throw std::runtime_error("missing string field in model config: " + key);
    return match[1].str();
}

std::size_t size_field(const std::string& json, const std::string& key) {
    const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*([0-9]+)");
    std::smatch match;
    if (!std::regex_search(json, match, pattern))
        throw std::runtime_error("missing integer field in model config: " + key);
    try {
        return static_cast<std::size_t>(std::stoull(match[1].str()));
    } catch (const std::exception&) {
        throw std::runtime_error("invalid integer field in model config: " + key);
    }
}

double double_field(const std::string& json, const std::string& key) {
    const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*(-?(?:[0-9]+\\.?[0-9]*|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?)");
    std::smatch match;
    if (!std::regex_search(json, match, pattern))
        throw std::runtime_error("missing numeric field in model config: " + key);
    try {
        return std::stod(match[1].str());
    } catch (const std::exception&) {
        throw std::runtime_error("invalid numeric field in model config: " + key);
    }
}

bool bool_field(const std::string& json, const std::string& key) {
    const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*(true|false)");
    std::smatch match;
    if (!std::regex_search(json, match, pattern))
        throw std::runtime_error("missing boolean field in model config: " + key);
    return match[1].str() == "true";
}

} // namespace

ModelConfig load_model_config(const std::filesystem::path& path) {
    const std::string json = read_file(path);
    if (string_field(json, "model_type") != "numi_bolt")
        throw std::runtime_error("model config is not a numi_bolt artifact");
    if (string_field(json, "initialization") != "random")
        throw std::runtime_error("Numi-BOLT only accepts its declared random-init model artifacts");
    if (bool_field(json, "pretrained_weights"))
        throw std::runtime_error("pretrained_weights must be false for this Numi-BOLT artifact");

    ModelConfig config;
    config.vocab_size = size_field(json, "vocab_size");
    config.hidden_size = size_field(json, "hidden_size");
    config.intermediate_size = size_field(json, "intermediate_size");
    config.num_layers = size_field(json, "num_layers");
    config.num_attention_heads = size_field(json, "num_attention_heads");
    config.num_key_value_heads = size_field(json, "num_key_value_heads");
    config.max_sequence_length = size_field(json, "max_sequence_length");
    config.rms_epsilon = static_cast<float>(double_field(json, "rms_epsilon"));
    config.rope_theta = double_field(json, "rope_theta");
    config.tie_word_embeddings = bool_field(json, "tie_word_embeddings");
    const std::string pairing = string_field(json, "rope_pairing");
    if (pairing == "interleaved") {
        config.rope_pairing = RopePairing::interleaved;
    } else if (pairing == "split_half") {
        config.rope_pairing = RopePairing::split_half;
    } else {
        throw std::runtime_error("unsupported rope_pairing in model config: " + pairing);
    }
    config.validate();
    return config;
}

} // namespace numi
