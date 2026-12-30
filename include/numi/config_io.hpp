#pragma once

#include "numi/config.hpp"

#include <filesystem>

namespace numi {

// Reads the flat config.json emitted by the Numi-BOLT training exporter.
// Unknown metadata fields are ignored; missing required model dimensions,
// malformed values, and invalid configurations throw std::runtime_error or
// std::invalid_argument before a model is loaded.
[[nodiscard]] ModelConfig load_model_config(const std::filesystem::path& path);

} // namespace numi
