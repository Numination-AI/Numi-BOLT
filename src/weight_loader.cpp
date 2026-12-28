#include "numi/weight_loader.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <utility>
#include <vector>

namespace numi {
namespace {

[[noreturn]] void fail(LoadErrorKind kind, const std::string& message) {
    throw WeightLoadError(kind, message);
}

std::uint64_t read_u64_le(const std::uint8_t* data) {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(data[i]) << (8 * i);
    return value;
}

std::uint32_t read_u32_le(const std::uint8_t* data) {
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(data[i]) << (8 * i);
    return value;
}

std::uint16_t read_u16_le(const std::uint8_t* data) {
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(data[0]) |
                                      (static_cast<std::uint16_t>(data[1]) << 8));
}

float bits_to_float(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Minimal strict JSON parser for weight-file headers: objects, arrays,
// strings (with escapes), numbers (lexeme retained), true/false/null.
// Duplicate object keys and trailing content are errors.
struct JsonValue {
    enum class Type { null_value, boolean, number, string, array, object };
    Type type = Type::null_value;
    bool boolean = false;
    std::string text; // string value, or number lexeme
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> object;

    [[nodiscard]] const JsonValue* find(const std::string& key) const {
        for (const auto& [name, value] : object)
            if (name == key) return &value;
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    JsonValue parse_document() {
        JsonValue value = parse_value(0);
        skip_whitespace();
        if (pos_ != input_.size()) fail_here("trailing content after JSON value");
        return value;
    }

private:
    [[noreturn]] void fail_here(const std::string& message) const {
        fail(LoadErrorKind::invalid_header, "invalid header JSON at byte " + std::to_string(pos_) + ": " + message);
    }

    void skip_whitespace() {
        while (pos_ < input_.size() &&
               (input_[pos_] == ' ' || input_[pos_] == '\t' || input_[pos_] == '\n' || input_[pos_] == '\r'))
            ++pos_;
    }

    char peek() {
        skip_whitespace();
        if (pos_ >= input_.size()) fail_here("unexpected end of input");
        return input_[pos_];
    }

    bool consume(char expected) {
        skip_whitespace();
        if (pos_ < input_.size() && input_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect_literal(std::string_view literal) {
        if (input_.substr(pos_, literal.size()) != literal) fail_here("invalid literal");
        pos_ += literal.size();
    }

    void append_utf8(std::string& out, std::uint32_t code_point) {
        if (code_point < 0x80) {
            out.push_back(static_cast<char>(code_point));
        } else if (code_point < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
            out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        } else if (code_point < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
            out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
            out.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
        }
    }

    std::uint32_t parse_hex4() {
        if (pos_ + 4 > input_.size()) fail_here("truncated unicode escape");
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = input_[pos_++];
            value <<= 4;
            if (c >= '0' && c <= '9')
                value |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f')
                value |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F')
                value |= static_cast<std::uint32_t>(c - 'A' + 10);
            else
                fail_here("invalid unicode escape");
        }
        return value;
    }

    std::string parse_string() {
        skip_whitespace();
        if (pos_ >= input_.size() || input_[pos_] != '"') fail_here("expected string");
        ++pos_;
        std::string out;
        while (true) {
            if (pos_ >= input_.size()) fail_here("unterminated string");
            const char c = input_[pos_++];
            if (c == '"') break;
            if (static_cast<unsigned char>(c) < 0x20) fail_here("control character in string");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= input_.size()) fail_here("unterminated escape");
            const char escape = input_[pos_++];
            switch (escape) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                std::uint32_t code = parse_hex4();
                if (code >= 0xD800 && code <= 0xDBFF) {
                    if (pos_ + 2 > input_.size() || input_[pos_] != '\\' || input_[pos_ + 1] != 'u')
                        fail_here("unpaired high surrogate");
                    pos_ += 2;
                    const std::uint32_t low = parse_hex4();
                    if (low < 0xDC00 || low > 0xDFFF) fail_here("unpaired high surrogate");
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                } else if (code >= 0xDC00 && code <= 0xDFFF) {
                    fail_here("unpaired low surrogate");
                }
                append_utf8(out, code);
                break;
            }
            default: fail_here("invalid escape");
            }
        }
        return out;
    }

    JsonValue parse_number() {
        skip_whitespace();
        const std::size_t start = pos_;
        if (pos_ < input_.size() && input_[pos_] == '-') ++pos_;
        if (pos_ >= input_.size()) fail_here("invalid number");
        if (input_[pos_] == '0') {
            ++pos_;
        } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
        } else {
            fail_here("invalid number");
        }
        if (pos_ < input_.size() && input_[pos_] == '.') {
            ++pos_;
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') fail_here("invalid number");
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) ++pos_;
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') fail_here("invalid number");
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
        }
        JsonValue value;
        value.type = JsonValue::Type::number;
        value.text = std::string(input_.substr(start, pos_ - start));
        return value;
    }

    JsonValue parse_array(std::size_t depth) {
        JsonValue value;
        value.type = JsonValue::Type::array;
        ++pos_; // '['
        if (consume(']')) return value;
        while (true) {
            value.array.push_back(parse_value(depth + 1));
            if (consume(']')) break;
            if (!consume(',')) fail_here("expected ',' or ']' in array");
        }
        return value;
    }

    JsonValue parse_object(std::size_t depth) {
        JsonValue value;
        value.type = JsonValue::Type::object;
        ++pos_; // '{'
        if (consume('}')) return value;
        while (true) {
            std::string key = parse_string();
            for (const auto& [existing, ignored] : value.object) {
                (void)ignored;
                if (existing == key) fail_here("duplicate key \"" + key + "\"");
            }
            if (!consume(':')) fail_here("expected ':' in object");
            JsonValue member = parse_value(depth + 1);
            value.object.emplace_back(std::move(key), std::move(member));
            if (consume('}')) break;
            if (!consume(',')) fail_here("expected ',' or '}' in object");
        }
        return value;
    }

    JsonValue parse_value(std::size_t depth) {
        if (depth > 32) fail_here("JSON nesting too deep");
        const char c = peek();
        JsonValue value;
        switch (c) {
        case '{': return parse_object(depth);
        case '[': return parse_array(depth);
        case '"':
            value.type = JsonValue::Type::string;
            value.text = parse_string();
            return value;
        case 't':
            expect_literal("true");
            value.type = JsonValue::Type::boolean;
            value.boolean = true;
            return value;
        case 'f':
            expect_literal("false");
            value.type = JsonValue::Type::boolean;
            return value;
        case 'n':
            expect_literal("null");
            return value;
        default:
            return parse_number();
        }
    }

    std::string_view input_;
    std::size_t pos_ = 0;
};

std::size_t json_unsigned(const JsonValue& value, const std::string& what) {
    if (value.type != JsonValue::Type::number) fail(LoadErrorKind::invalid_header, what + " must be an array of integers");
    for (const char c : value.text)
        if (c < '0' || c > '9')
            fail(LoadErrorKind::invalid_header, what + " must contain unsigned integers");
    std::size_t result = 0;
    const auto [ptr, ec] = std::from_chars(value.text.data(), value.text.data() + value.text.size(), result);
    if (ec != std::errc()) fail(LoadErrorKind::invalid_header, what + " integer overflow");
    return result;
}

std::size_t dtype_size(WeightDtype dtype) {
    switch (dtype) {
    case WeightDtype::float32: return 4;
    case WeightDtype::float16: return 2;
    case WeightDtype::bfloat16: return 2;
    case WeightDtype::float64: return 8;
    case WeightDtype::int64: return 8;
    case WeightDtype::int32: return 4;
    case WeightDtype::int16: return 2;
    case WeightDtype::int8: return 1;
    case WeightDtype::uint8: return 1;
    case WeightDtype::boolean: return 1;
    }
    return 0;
}

std::optional<WeightDtype> dtype_from_name(const std::string& name) {
    if (name == "F32") return WeightDtype::float32;
    if (name == "F16") return WeightDtype::float16;
    if (name == "BF16") return WeightDtype::bfloat16;
    if (name == "F64") return WeightDtype::float64;
    if (name == "I64") return WeightDtype::int64;
    if (name == "I32") return WeightDtype::int32;
    if (name == "I16") return WeightDtype::int16;
    if (name == "I8") return WeightDtype::int8;
    if (name == "U8") return WeightDtype::uint8;
    if (name == "BOOL") return WeightDtype::boolean;
    return std::nullopt;
}

float decode_float16(std::uint16_t bits) {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000) << 16;
    const std::uint32_t exponent = (bits >> 10) & 0x1F;
    const std::uint32_t fraction = bits & 0x3FF;
    double magnitude;
    if (exponent == 0x1F) {
        magnitude = fraction == 0 ? std::numeric_limits<double>::infinity()
                                  : std::numeric_limits<double>::quiet_NaN();
    } else if (exponent == 0) {
        magnitude = std::ldexp(static_cast<double>(fraction), -24);
    } else {
        magnitude = std::ldexp(1.0 + static_cast<double>(fraction) / 1024.0, static_cast<int>(exponent) - 15);
    }
    const double value = sign != 0 ? -magnitude : magnitude;
    return static_cast<float>(value);
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path, const LoadOptions& options) {
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec) {
        if (!std::filesystem::exists(path))
            fail(LoadErrorKind::file_not_found, "weight file not found: " + path.string());
        fail(LoadErrorKind::io_error, "cannot stat weight file: " + path.string());
    }
    if (size > options.max_file_bytes)
        fail(LoadErrorKind::invalid_header, "weight file exceeds the maximum size: " + path.string());
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(LoadErrorKind::io_error, "cannot open weight file: " + path.string());
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    if (!bytes.empty()) {
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (in.gcount() != static_cast<std::streamsize>(bytes.size()))
            fail(LoadErrorKind::io_error, "short read on weight file: " + path.string());
    }
    return bytes;
}

std::string layer_name(const std::string& pattern, std::size_t layer) {
    std::string result = pattern;
    const std::string token = "{layer}";
    const std::size_t at = result.find(token);
    if (at != std::string::npos) result.replace(at, token.size(), std::to_string(layer));
    return result;
}

} // namespace

WeightLoadError::WeightLoadError(LoadErrorKind kind, const std::string& message)
    : std::runtime_error(message), kind_(kind) {}

std::optional<WeightFormat> detect_weight_format(const std::vector<std::uint8_t>& bytes) {
    if (bytes.size() < 10) return std::nullopt;
    const std::uint64_t header_length = read_u64_le(bytes.data());
    if (header_length == 0 || header_length > bytes.size() - 8) return std::nullopt;
    const std::size_t begin = 8;
    const std::size_t end = begin + static_cast<std::size_t>(header_length);
    std::size_t first = begin;
    while (first < end && (bytes[first] == ' ' || bytes[first] == '\t' || bytes[first] == '\n' || bytes[first] == '\r'))
        ++first;
    if (first >= end || bytes[first] != '{') return std::nullopt;
    return WeightFormat::safetensors;
}

WeightFile WeightFile::open(const std::filesystem::path& path, const LoadOptions& options) {
    std::vector<std::uint8_t> bytes = read_file(path, options);
    if (!detect_weight_format(bytes).has_value())
        fail(LoadErrorKind::unsupported_format, "unrecognized weight file format: " + path.string());
    return parse_safetensors(std::move(bytes), options);
}

WeightFile WeightFile::open(const std::filesystem::path& path, WeightFormat format, const LoadOptions& options) {
    std::vector<std::uint8_t> bytes = read_file(path, options);
    if (format == WeightFormat::safetensors) return parse_safetensors(std::move(bytes), options);
    fail(LoadErrorKind::unsupported_format, "unsupported weight format");
}

WeightFile WeightFile::parse_safetensors(std::vector<std::uint8_t> bytes, const LoadOptions& options) {
    if (bytes.size() < 8) fail(LoadErrorKind::corrupt_file, "file too small for a SafeTensors header");
    const std::uint64_t header_length = read_u64_le(bytes.data());
    if (header_length > options.max_header_bytes)
        fail(LoadErrorKind::invalid_header, "SafeTensors header exceeds the maximum size");
    if (header_length > bytes.size() - 8)
        fail(LoadErrorKind::corrupt_file, "SafeTensors header extends past the end of the file");
    const std::size_t data_begin = 8 + static_cast<std::size_t>(header_length);
    const std::size_t data_length = bytes.size() - data_begin;

    const std::string_view header_text(reinterpret_cast<const char*>(bytes.data() + 8),
                                       static_cast<std::size_t>(header_length));
    const JsonValue root = JsonParser(header_text).parse_document();
    if (root.type != JsonValue::Type::object)
        fail(LoadErrorKind::invalid_header, "SafeTensors header must be a JSON object");

    WeightFile file;
    file.format_ = WeightFormat::safetensors;
    file.data_begin_ = data_begin;

    constexpr std::size_t kMaxRank = 16;
    const std::size_t size_max = std::numeric_limits<std::size_t>::max();
    for (const auto& [name, entry] : root.object) {
        if (name == "__metadata__") {
            if (entry.type != JsonValue::Type::object)
                fail(LoadErrorKind::invalid_header, "__metadata__ must be an object");
            for (const auto& [key, value] : entry.object)
                if (value.type != JsonValue::Type::string)
                    fail(LoadErrorKind::invalid_header, "__metadata__ values must be strings: " + key);
            continue;
        }
        if (file.descriptors_.size() >= options.max_tensors)
            fail(LoadErrorKind::invalid_header, "too many tensors in weight file");
        if (entry.type != JsonValue::Type::object)
            fail(LoadErrorKind::invalid_header, "tensor entry must be an object: " + name);
        if (entry.object.size() != 3)
            fail(LoadErrorKind::invalid_header, "tensor entry must have exactly dtype, shape, data_offsets: " + name);
        const JsonValue* dtype_value = entry.find("dtype");
        const JsonValue* shape_value = entry.find("shape");
        const JsonValue* offsets_value = entry.find("data_offsets");
        if (dtype_value == nullptr || shape_value == nullptr || offsets_value == nullptr)
            fail(LoadErrorKind::invalid_header, "tensor entry missing dtype/shape/data_offsets: " + name);
        if (dtype_value->type != JsonValue::Type::string)
            fail(LoadErrorKind::invalid_header, "dtype must be a string: " + name);
        const std::optional<WeightDtype> dtype = dtype_from_name(dtype_value->text);
        if (!dtype.has_value())
            fail(LoadErrorKind::unsupported_dtype, "unknown dtype \"" + dtype_value->text + "\" for tensor " + name);
        if (shape_value->type != JsonValue::Type::array)
            fail(LoadErrorKind::invalid_header, "shape must be an array: " + name);
        if (shape_value->array.size() > kMaxRank)
            fail(LoadErrorKind::invalid_shape, "tensor rank too large: " + name);

        TensorDescriptor descriptor;
        descriptor.name = name;
        descriptor.dtype = *dtype;
        std::size_t count = 1;
        for (const JsonValue& dim : shape_value->array) {
            const std::size_t value = json_unsigned(dim, "shape of " + name);
            descriptor.shape.push_back(value);
            if (value != 0 && count > size_max / value)
                fail(LoadErrorKind::invalid_shape, "tensor element count overflow: " + name);
            count = value == 0 ? 0 : count * value;
        }
        descriptor.element_count = shape_value->array.empty() ? 1 : count;
        const std::size_t element_bytes = dtype_size(*dtype);
        if (element_bytes != 0 && descriptor.element_count > size_max / element_bytes)
            fail(LoadErrorKind::invalid_shape, "tensor byte size overflow: " + name);
        descriptor.byte_size = descriptor.element_count * element_bytes;

        if (offsets_value->type != JsonValue::Type::array || offsets_value->array.size() != 2)
            fail(LoadErrorKind::invalid_header, "data_offsets must be a pair: " + name);
        const std::size_t begin = json_unsigned(offsets_value->array[0], "data_offsets of " + name);
        const std::size_t end = json_unsigned(offsets_value->array[1], "data_offsets of " + name);
        if (begin > end || end - begin != descriptor.byte_size)
            fail(LoadErrorKind::invalid_offset, "data_offsets inconsistent with shape/dtype for tensor " + name);
        if (end > data_length)
            fail(LoadErrorKind::invalid_offset, "data_offsets beyond the data region for tensor " + name);
        descriptor.data_offset = begin;
        file.descriptors_.push_back(std::move(descriptor));
    }

    std::vector<const TensorDescriptor*> sorted;
    sorted.reserve(file.descriptors_.size());
    for (const TensorDescriptor& descriptor : file.descriptors_) sorted.push_back(&descriptor);
    std::sort(sorted.begin(), sorted.end(), [](const TensorDescriptor* a, const TensorDescriptor* b) {
        return a->data_offset < b->data_offset;
    });
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        const std::size_t previous_end = sorted[i - 1]->data_offset + sorted[i - 1]->byte_size;
        if (sorted[i]->data_offset < previous_end)
            fail(LoadErrorKind::corrupt_file, "overlapping tensor data: " + sorted[i - 1]->name + ", " +
                                                  sorted[i]->name);
    }

    file.bytes_ = std::move(bytes);
    return file;
}

bool WeightFile::contains(const std::string& name) const {
    for (const TensorDescriptor& descriptor : descriptors_)
        if (descriptor.name == name) return true;
    return false;
}

Tensor WeightFile::tensor(const std::string& name) const {
    const TensorDescriptor* found = nullptr;
    for (const TensorDescriptor& descriptor : descriptors_)
        if (descriptor.name == name) found = &descriptor;
    if (found == nullptr) fail(LoadErrorKind::missing_weight, "tensor not found in weight file: " + name);
    const TensorDescriptor& descriptor = *found;
    if (descriptor.shape.empty())
        fail(LoadErrorKind::invalid_shape, "scalar tensors cannot convert to numi::Tensor: " + name);
    for (const std::size_t dim : descriptor.shape)
        if (dim == 0) fail(LoadErrorKind::invalid_shape, "zero-size dimension cannot convert to numi::Tensor: " + name);

    const std::uint8_t* data = bytes_.data() + data_begin_ + descriptor.data_offset;
    std::vector<float> values(descriptor.element_count);
    const auto checked = [&name](float value) {
        if (!std::isfinite(value))
            fail(LoadErrorKind::invalid_tensor, "non-finite value in tensor " + name);
        return value;
    };
    switch (descriptor.dtype) {
    case WeightDtype::float32:
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = checked(bits_to_float(read_u32_le(data + 4 * i)));
        break;
    case WeightDtype::float16:
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = checked(decode_float16(read_u16_le(data + 2 * i)));
        break;
    case WeightDtype::bfloat16:
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = checked(bits_to_float(static_cast<std::uint32_t>(read_u16_le(data + 2 * i)) << 16));
        break;
    case WeightDtype::float64:
        for (std::size_t i = 0; i < values.size(); ++i) {
            std::uint64_t bits = 0;
            for (int b = 0; b < 8; ++b) bits |= static_cast<std::uint64_t>(data[8 * i + b]) << (8 * b);
            double converted;
            std::memcpy(&converted, &bits, sizeof(converted));
            values[i] = checked(static_cast<float>(converted));
        }
        break;
    default:
        fail(LoadErrorKind::unsupported_dtype, "dtype cannot convert to float32 tensor: " + name);
    }
    return Tensor(descriptor.shape, std::move(values));
}

Transformer build_model(const ModelConfig& config, const WeightFile& file, const ModelWeightNames& names,
                        const LoadOptions& options) {
    config.validate();
    std::set<std::string> expected;
    const auto fetch = [&](const std::string& name, bool allow_transpose) {
        expected.insert(name);
        Tensor tensor = file.tensor(name);
        if (allow_transpose && options.transposed_matrices && tensor.rank() == 2) tensor = tensor.transpose();
        return tensor;
    };

    TransformerWeights weights{
        fetch(names.embedding, true),
        {},
        fetch(names.final_norm, false),
        std::nullopt,
    };
    for (std::size_t layer = 0; layer < config.num_layers; ++layer) {
        weights.layers.push_back(DecoderWeights{
            fetch(layer_name(names.attention_norm, layer), false),
            fetch(layer_name(names.wq, layer), true),
            fetch(layer_name(names.wk, layer), true),
            fetch(layer_name(names.wv, layer), true),
            fetch(layer_name(names.wo, layer), true),
            fetch(layer_name(names.ffn_norm, layer), false),
            fetch(layer_name(names.w_gate, layer), true),
            fetch(layer_name(names.w_up, layer), true),
            fetch(layer_name(names.w_down, layer), true),
        });
    }
    if (config.tie_word_embeddings) {
        if (file.contains(names.lm_head))
            fail(LoadErrorKind::shape_mismatch,
                 "lm_head present but embeddings are tied; refusing to discard it: " + names.lm_head);
    } else {
        weights.lm_head = fetch(names.lm_head, true);
    }
    for (const TensorDescriptor& descriptor : file.descriptors())
        if (expected.count(descriptor.name) == 0)
            fail(LoadErrorKind::unexpected_weight, "unexpected tensor in weight file: " + descriptor.name);

    return Transformer(config, std::move(weights));
}

std::pair<Transformer, LoadReport> load_model(const std::filesystem::path& path, const ModelConfig& config,
                                              const ModelWeightNames& names, const LoadOptions& options) {
    const auto started = std::chrono::steady_clock::now();
    WeightFile file = WeightFile::open(path, options);
    Transformer model = build_model(config, file, names, options);

    LoadReport report;
    report.path = path;
    report.format = file.format();
    report.tensor_count = file.descriptors().size();
    for (const TensorDescriptor& descriptor : file.descriptors()) {
        if (report.total_elements > std::numeric_limits<std::size_t>::max() - descriptor.element_count)
            fail(LoadErrorKind::corrupt_file, "total element count overflow");
        report.total_elements += descriptor.element_count;
    }
    std::error_code size_ec;
    report.file_bytes = static_cast<std::size_t>(std::filesystem::file_size(path, size_ec));
    report.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return {std::move(model), std::move(report)};
}

} // namespace numi
