#pragma once

#include "numi/config.hpp"
#include "numi/tensor.hpp"
#include "numi/transformer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace numi {

// Weight loading for Numi-BOLT. Currently supported format: SafeTensors
// (isolated reader; whether the training pipeline exports it is still to
// be confirmed by its owner — see docs/WEIGHT_LOADER.md). Files are treated
// as untrusted input: every header field, offset and size is validated
// before anything is allocated from it.

enum class WeightFormat {
    safetensors,
};

enum class LoadErrorKind {
    file_not_found,
    io_error,
    unsupported_format,
    invalid_header,
    corrupt_file,
    unsupported_dtype,
    invalid_shape,
    invalid_offset,
    invalid_tensor,
    missing_weight,
    unexpected_weight,
    shape_mismatch,
};

class WeightLoadError : public std::runtime_error {
public:
    WeightLoadError(LoadErrorKind kind, const std::string& message);
    [[nodiscard]] LoadErrorKind kind() const noexcept { return kind_; }

private:
    LoadErrorKind kind_;
};

enum class WeightDtype {
    float32,
    float16,
    bfloat16,
    float64,
    int64,
    int32,
    int16,
    int8,
    uint8,
    boolean,
};

// One tensor entry of a weight file: metadata only, no data ownership.
struct TensorDescriptor {
    std::string name;
    std::vector<std::size_t> shape;
    WeightDtype dtype = WeightDtype::float32;
    std::size_t element_count = 0;
    std::size_t byte_size = 0;
    std::size_t data_offset = 0; // relative to the data region (after the header)
};

struct LoadOptions {
    std::size_t max_file_bytes = std::size_t{1} << 33;     // 8 GiB
    std::size_t max_header_bytes = std::size_t{1} << 26;   // 64 MiB
    std::size_t max_tensors = 100000;
    // Matrices stored as [out, in] instead of the runtime's [in, out] are
    // transposed during mapping when this is set. Never guessed.
    bool transposed_matrices = false;
};

// Detects the format from file content (not the extension): SafeTensors is
// recognized by a plausible header length followed by a JSON object.
// Returns std::nullopt when nothing matches.
[[nodiscard]] std::optional<WeightFormat> detect_weight_format(const std::vector<std::uint8_t>& bytes);

// An opened, fully validated weight file. Descriptors are validated at open
// time; tensor data is converted (and finiteness-checked) on demand by
// tensor(), which returns an owning Tensor independent of this file.
class WeightFile {
public:
    // Reads and validates the whole file. With an explicit format, a
    // mismatch is an unsupported_format error; without one, detection runs
    // and an unrecognized file is also unsupported_format.
    // Throws WeightLoadError (also std::bad_alloc on genuine OOM).
    [[nodiscard]] static WeightFile open(const std::filesystem::path& path, const LoadOptions& options = {});
    [[nodiscard]] static WeightFile open(const std::filesystem::path& path, WeightFormat format,
                                         const LoadOptions& options = {});

    [[nodiscard]] WeightFormat format() const noexcept { return format_; }
    [[nodiscard]] const std::vector<TensorDescriptor>& descriptors() const noexcept { return descriptors_; }
    [[nodiscard]] bool contains(const std::string& name) const;
    // Converts the named tensor to float32 storage. Only float32/float16/
    // bfloat16/float64 entries convert; other dtypes throw
    // unsupported_dtype, non-finite results throw invalid_tensor, and an
    // unknown name throws missing_weight.
    [[nodiscard]] Tensor tensor(const std::string& name) const;

private:
    WeightFile() = default;
    static WeightFile parse_safetensors(std::vector<std::uint8_t> bytes, const LoadOptions& options);

    WeightFormat format_ = WeightFormat::safetensors;
    std::vector<std::uint8_t> bytes_;
    std::size_t data_begin_ = 0; // offset of the data region inside bytes_
    std::vector<TensorDescriptor> descriptors_;
};

// Explicit exporter contract: which tensor names feed which parameter.
// Defaults are the names Numi-BOLT asks the training pipeline to export
// (docs/WEIGHT_LOADER.md); override them to match the real exporter. No
// fuzzy matching is ever done. `{layer}` in per-layer names is replaced by
// the decimal layer index.
struct ModelWeightNames {
    std::string embedding = "embedding.weight";
    std::string final_norm = "final_norm.weight";
    std::string lm_head = "lm_head.weight";
    std::string attention_norm = "layers.{layer}.attention_norm.weight";
    std::string wq = "layers.{layer}.wq.weight";
    std::string wk = "layers.{layer}.wk.weight";
    std::string wv = "layers.{layer}.wv.weight";
    std::string wo = "layers.{layer}.wo.weight";
    std::string ffn_norm = "layers.{layer}.ffn_norm.weight";
    std::string w_gate = "layers.{layer}.w_gate.weight";
    std::string w_up = "layers.{layer}.w_up.weight";
    std::string w_down = "layers.{layer}.w_down.weight";
};

struct LoadReport {
    std::filesystem::path path;
    WeightFormat format = WeightFormat::safetensors;
    std::size_t tensor_count = 0;
    std::size_t total_elements = 0;
    std::size_t file_bytes = 0;
    double elapsed_seconds = 0.0;
};

// Maps every expected parameter (strictly: missing -> missing_weight,
// unmapped extra tensors -> unexpected_weight, a present lm_head while
// embeddings are tied -> shape_mismatch) and builds a Transformer.
// Transactional: on any error nothing is returned and no partial model
// exists. Throws WeightLoadError, and std::invalid_argument from
// ModelConfig/Transformer validation for an incompatible configuration.
[[nodiscard]] Transformer build_model(const ModelConfig& config, const WeightFile& file,
                                      const ModelWeightNames& names = {}, const LoadOptions& options = {});

// open + build_model with a measured LoadReport.
[[nodiscard]] std::pair<Transformer, LoadReport> load_model(const std::filesystem::path& path,
                                                            const ModelConfig& config,
                                                            const ModelWeightNames& names = {},
                                                            const LoadOptions& options = {});

} // namespace numi
