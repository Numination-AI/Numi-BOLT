#include "tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace numi {

namespace {

// ---------- JSON minimalista (autocontenido; el tokenizer no depende de
// numi_core ni de terceros) ----------

enum class JsonType { Null, Bool, Number, String, Array, Object };

struct JsonValue {
    JsonType type = JsonType::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> object;

    const JsonValue* find(const std::string& key) const {
        for (const auto& [k, v] : object)
            if (k == key) return &v;
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    JsonValue parse_document() {
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != input_.size()) fail("contenido despues del valor JSON");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("JSON invalido en byte " +
                                 std::to_string(pos_) + ": " + msg);
    }

    void skip_ws() {
        while (pos_ < input_.size() &&
               (input_[pos_] == ' ' || input_[pos_] == '\t' ||
                input_[pos_] == '\n' || input_[pos_] == '\r'))
            ++pos_;
    }

    char peek() {
        skip_ws();
        if (pos_ >= input_.size()) fail("fin de entrada inesperado");
        return input_[pos_];
    }

    bool consume(char expected) {
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect_literal(std::string_view lit) {
        if (input_.compare(pos_, lit.size(), lit) != 0) fail("literal invalido");
        pos_ += lit.size();
    }

    std::size_t read_unsigned() {
        skip_ws();
        if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9')
            fail("numero esperado");
        std::size_t value = 0;
        while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
            if (value > (std::numeric_limits<std::size_t>::max() -
                         static_cast<std::size_t>(input_[pos_] - '0')) / 10)
                fail("desbordamiento de numero");
            value = value * 10 + static_cast<std::size_t>(input_[pos_] - '0');
            ++pos_;
        }
        return value;
    }

    std::string read_string() {
        skip_ws();
        if (pos_ >= input_.size() || input_[pos_] != '"') fail("cadena esperada");
        ++pos_; // "
        std::string out;
        while (true) {
            if (pos_ >= input_.size()) fail("cadena no cerrada");
            char c = input_[pos_++];
            if (c == '"') break;
            if (static_cast<unsigned char>(c) < 0x20) fail("control en cadena");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= input_.size()) fail("escape no cerrado");
            char e = input_[pos_++];
            switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (pos_ + 4 > input_.size()) fail("escape unicode truncado");
                unsigned int cp = 0;
                for (int i = 0; i < 4; ++i) {
                    char h = input_[pos_++];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= h - '0';
                    else if (h >= 'a' && h <= 'f') cp |= h - 'a' + 10;
                    else if (h >= 'A' && h <= 'F') cp |= h - 'A' + 10;
                    else fail("escape unicode invalido");
                }
                if (cp < 0x80) {
                    out.push_back(static_cast<char>(cp));
                } else if (cp < 0x800) {
                    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else if (cp < 0x10000) {
                    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else {
                    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                }
                break;
            }
            default: fail("escape invalido");
            }
        }
        return out;
    }

    JsonValue parse_value() {
        char c = peek();
        JsonValue v;
        switch (c) {
        case '{': return parse_object();
        case '[': return parse_array();
        case '"': v.type = JsonType::String; v.str = read_string(); return v;
        case 't': expect_literal("true"); v.type = JsonType::Bool; v.boolean = true; return v;
        case 'f': expect_literal("false"); v.type = JsonType::Bool; v.boolean = false; return v;
        case 'n': expect_literal("null"); return v;
        default:
            if (c == '-' || (c >= '0' && c <= '9')) {
                v.type = JsonType::Number;
                v.number = static_cast<double>(read_unsigned());
                return v;
            }
            fail("valor JSON invalido");
        }
    }

    JsonValue parse_array() {
        JsonValue v;
        v.type = JsonType::Array;
        ++pos_; // [
        if (consume(']')) return v;
        while (true) {
            v.array.push_back(parse_value());
            if (consume(']')) break;
            if (!consume(',')) fail("',' o ']' esperado en array");
        }
        return v;
    }

    JsonValue parse_object() {
        JsonValue v;
        v.type = JsonType::Object;
        ++pos_; // {
        if (consume('}')) return v;
        while (true) {
            std::string key = read_string();
            if (!consume(':')) fail("':' esperado en objeto");
            JsonValue member = parse_value();
            v.object.emplace_back(std::move(key), std::move(member));
            if (consume('}')) break;
            if (!consume(',')) fail("',' o '}' esperado en objeto");
        }
        return v;
    }

    std::string_view input_;
    std::size_t pos_ = 0;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20 || c >= 0x7F) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04X", c);
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

std::size_t json_get_unsigned(const JsonValue& v, const std::string& what) {
    if (v.type != JsonType::Number)
        throw std::runtime_error(what + " debe ser un numero");
    if (v.number < 0.0 || v.number > static_cast<double>(
            std::numeric_limits<std::size_t>::max()))
        throw std::runtime_error(what + " fuera de rango");
    return static_cast<std::size_t>(v.number);
}

} // namespace

// ---------- Tokenizer ----------

Tokenizer::Tokenizer() = default;

Tokenizer::Tokenizer(TokenizerConfig config) : config_(std::move(config)) {}

void Tokenizer::build_special_tokens() {
    const std::vector<std::pair<std::string*, std::size_t*>> slots = {
        {&config_.bos_token, &bos_id_}, {&config_.eos_token, &eos_id_},
        {&config_.pad_token, &pad_id_}, {&config_.unk_token, &unk_id_},
        {&config_.mask_token, &mask_id_}, {&config_.sep_token, &sep_id_},
        {&config_.cls_token, &cls_id_},
    };
    std::set<std::string> seen;
    std::size_t next_id = 0;
    for (const auto& [ptr, id_slot] : slots) {
        const std::string& tok = *ptr;
        if (tok.empty()) continue;
        if (!seen.insert(tok).second) continue; // duplicado: id de la primera aparicion
        *id_slot = next_id++;
        add_token(tok);
    }
}

void Tokenizer::add_token(const std::string& bytes) {
    auto it = token_to_id_.find(bytes);
    if (it != token_to_id_.end()) return; // ya existe: no duplicar ni reasignar
    std::size_t id = id_to_token_.size();
    id_to_token_.push_back(bytes);
    token_to_id_.emplace(bytes, id);
}

std::size_t Tokenizer::token_id(const std::string& token) const {
    auto it = token_to_id_.find(token);
    if (it == token_to_id_.end()) return unk_id_;
    return it->second;
}

void Tokenizer::train(const std::vector<std::string>& corpus,
                      const TokenizerConfig& config) {
    if (corpus.empty())
        throw std::invalid_argument("corpus de entrenamiento vacio");
    if (config.vocab_size == 0)
        throw std::invalid_argument("vocab_size debe ser mayor que cero");

    config_ = config;
    id_to_token_.clear();
    token_to_id_.clear();
    merges_.clear();
    result_id_.clear();
    pair_rank_.clear();
    trained_ = false;

    build_special_tokens();

    // Tokens base: los 256 bytes, siempre presentes (reversibilidad byte a byte).
    byte_base_ = id_to_token_.size();
    for (std::size_t b = 0; b < 256; ++b) {
        std::string byte_token(1, static_cast<char>(b));
        add_token(byte_token);
    }

    // Documentos como vectores de IDs iniciales (un byte = un token).
    std::vector<std::vector<std::size_t>> docs;
    docs.reserve(corpus.size());
    for (const std::string& text : corpus) {
        std::vector<std::size_t> doc;
        doc.reserve(text.size());
        for (unsigned char c : text) doc.push_back(byte_base_ + c);
        docs.push_back(std::move(doc));
    }

    auto count_pairs = [&]() {
        std::map<std::pair<std::size_t, std::size_t>, std::size_t> freq;
        for (const auto& doc : docs) {
            for (std::size_t i = 0; i + 1 < doc.size(); ++i)
                ++freq[{doc[i], doc[i + 1]}];
        }
        return freq;
    };

    while (id_to_token_.size() < config_.vocab_size) {
        auto freq = count_pairs();
        if (freq.empty()) break;

        std::pair<std::size_t, std::size_t> best_pair;
        std::size_t best_freq = 0;
        bool found = false;
        for (const auto& [pair, f] : freq) {
            if (!found || f > best_freq) {
                best_pair = pair;
                best_freq = f;
                found = true;
            }
        }
        if (!found || best_freq < config_.min_frequency) break;

        std::string new_token = id_to_token_[best_pair.first] +
                                id_to_token_[best_pair.second];
        add_token(new_token);
        std::size_t new_id = id_to_token_.size() - 1;
        std::size_t rank = merges_.size();
        merges_.push_back(best_pair);
        result_id_.push_back(new_id);
        pair_rank_[best_pair] = rank;

        // Aplicar fusion a todos los documentos.
        std::size_t a = best_pair.first, b = best_pair.second, c = new_id;
        for (auto& doc : docs) {
            std::vector<std::size_t> next;
            next.reserve(doc.size());
            for (std::size_t i = 0; i < doc.size(); ++i) {
                if (i + 1 < doc.size() && doc[i] == a && doc[i + 1] == b) {
                    next.push_back(c);
                    ++i;
                } else {
                    next.push_back(doc[i]);
                }
            }
            doc = std::move(next);
        }
    }

    trained_ = true;
}

void Tokenizer::validate() const {
    if (!trained_) throw std::logic_error("tokenizer no entrenado");
    if (id_to_token_.size() != token_to_id_.size())
        throw std::runtime_error("vocabulario inconsistente: ids y tokens");
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
        auto it = token_to_id_.find(id_to_token_[i]);
        if (it == token_to_id_.end() || it->second != i)
            throw std::runtime_error("token " + std::to_string(i) +
                                     " no mapeable de vuelta");
    }
    for (std::size_t id : {bos_id_, eos_id_, pad_id_, unk_id_, mask_id_, sep_id_, cls_id_})
        if (id >= id_to_token_.size())
            throw std::runtime_error("token especial con id fuera de rango");
    for (const auto& [a, b] : merges_)
        if (a >= id_to_token_.size() || b >= id_to_token_.size())
            throw std::runtime_error("fusion con id inexistente");
}

std::vector<std::size_t> Tokenizer::bytes_to_ids(const std::string& text) const {
    if (!trained_) throw std::logic_error("tokenizer no entrenado");
    std::vector<std::size_t> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back(byte_base_ + c);
    return ids;
}

std::vector<std::size_t> Tokenizer::bpe_encode_ids(
    const std::vector<std::size_t>& initial) const {
    std::vector<std::size_t> ids = initial;
    while (ids.size() > 1) {
        std::size_t best_i = ids.size();
        std::size_t best_rank = std::numeric_limits<std::size_t>::max();
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            auto it = pair_rank_.find({ids[i], ids[i + 1]});
            if (it != pair_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_i == ids.size()) break;
        std::size_t c = result_id_[best_rank];
        ids[best_i] = c;
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    }
    return ids;
}

std::string Tokenizer::apply_merges(const std::vector<std::size_t>& ids) const {
    std::string out;
    for (std::size_t id : ids) {
        if (id >= id_to_token_.size()) throw std::out_of_range("id fuera de rango");
        out += id_to_token_[id];
    }
    return out;
}

std::vector<std::size_t> Tokenizer::encode(const std::string& text) const {
    if (!trained_) throw std::logic_error("tokenizer no entrenado");
    std::vector<std::size_t> initial = bytes_to_ids(text);
    std::vector<std::size_t> merged = bpe_encode_ids(initial);
    if (config_.add_bos && bos_id_ < id_to_token_.size())
        merged.insert(merged.begin(), bos_id_);
    if (config_.add_eos && eos_id_ < id_to_token_.size())
        merged.push_back(eos_id_);
    return merged;
}

std::string Tokenizer::decode(const std::vector<std::size_t>& ids) const {
    if (!trained_) throw std::logic_error("tokenizer no entrenado");
    std::string out;
    for (std::size_t id : ids) {
        if (id >= id_to_token_.size()) throw std::out_of_range("id fuera de rango");
        if (config_.skip_special_tokens && is_special_id(id)) continue;
        out += id_to_token_[id];
    }
    return out;
}

std::vector<std::vector<std::size_t>> Tokenizer::encode_batch(
    const std::vector<std::string>& texts) const {
    std::vector<std::vector<std::size_t>> result;
    result.reserve(texts.size());
    for (const std::string& t : texts) result.push_back(encode(t));
    return result;
}

std::vector<std::string> Tokenizer::decode_batch(
    const std::vector<std::vector<std::size_t>>& batches) const {
    std::vector<std::string> result;
    result.reserve(batches.size());
    for (const auto& ids : batches) result.push_back(decode(ids));
    return result;
}

std::size_t Tokenizer::token_to_id(const std::string& token) const {
    auto it = token_to_id_.find(token);
    if (it == token_to_id_.end()) return unk_id_;
    return it->second;
}

std::optional<std::string> Tokenizer::id_to_token(std::size_t id) const {
    if (id >= id_to_token_.size()) return std::nullopt;
    return id_to_token_[id];
}

std::size_t Tokenizer::bos_id() const noexcept { return bos_id_; }
std::size_t Tokenizer::eos_id() const noexcept { return eos_id_; }
std::size_t Tokenizer::pad_id() const noexcept { return pad_id_; }
std::size_t Tokenizer::unk_id() const noexcept { return unk_id_; }
std::size_t Tokenizer::mask_id() const noexcept { return mask_id_; }
std::size_t Tokenizer::sep_id() const noexcept { return sep_id_; }
std::size_t Tokenizer::cls_id() const noexcept { return cls_id_; }

bool Tokenizer::is_special_token(const std::string& token) const {
    return token_to_id_.count(token) > 0 &&
           (token == config_.bos_token || token == config_.eos_token ||
            token == config_.pad_token || token == config_.unk_token ||
            token == config_.mask_token || token == config_.sep_token ||
            token == config_.cls_token);
}

bool Tokenizer::is_special_id(std::size_t id) const noexcept {
    return id == bos_id_ || id == eos_id_ || id == pad_id_ || id == unk_id_ ||
           id == mask_id_ || id == sep_id_ || id == cls_id_;
}

void Tokenizer::save(const std::filesystem::path& path) const {
    if (!trained_) throw std::runtime_error("tokenizer no entrenado: no se puede guardar");
    validate();

    std::ostringstream specials;
    specials << "{";
    bool first = true;
    auto emit = [&](const char* name, const std::string& tok) {
        if (tok.empty()) return;
        if (!first) specials << ",";
        first = false;
        specials << "\"" << name << "\":" << json_escape(tok);
    };
    emit("bos", config_.bos_token);
    emit("eos", config_.eos_token);
    emit("pad", config_.pad_token);
    emit("unk", config_.unk_token);
    emit("mask", config_.mask_token);
    emit("sep", config_.sep_token);
    emit("cls", config_.cls_token);
    specials << "}";

    std::ostringstream vocab;
    vocab << "[";
    first = true;
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
        if (!first) vocab << ",";
        first = false;
        vocab << "[" << i << ",["; // id, [bytes]
        for (std::size_t j = 0; j < id_to_token_[i].size(); ++j) {
            if (j) vocab << ",";
            vocab << static_cast<unsigned int>(
                static_cast<unsigned char>(id_to_token_[i][j]));
        }
        vocab << "]]";
    }
    vocab << "]";

    std::ostringstream merges;
    merges << "[";
    first = true;
    for (std::size_t r = 0; r < merges_.size(); ++r) {
        if (!first) merges << ",";
        first = false;
        merges << "[" << merges_[r].first << "," << merges_[r].second << "]";
    }
    merges << "]";

    std::string json = "{\n";
    json += "  \"format\":\"numi_tokenizer_v1\",\n";
    json += "  \"version\":1,\n";
    json += "  \"algorithm\":\"byte_level_bpe\",\n";
    json += "  \"vocab_size\":" + std::to_string(id_to_token_.size()) + ",\n";
    json += "  \"min_frequency\":" + std::to_string(config_.min_frequency) + ",\n";
    json += "  \"add_bos\":" + std::string(config_.add_bos ? "true" : "false") + ",\n";
    json += "  \"add_eos\":" + std::string(config_.add_eos ? "true" : "false") + ",\n";
    json += "  \"skip_special_tokens\":" +
            std::string(config_.skip_special_tokens ? "true" : "false") + ",\n";
    json += "  \"special_tokens\":" + specials.str() + ",\n";
    json += "  \"vocab\":" + vocab.str() + ",\n";
    json += "  \"merges\":" + merges.str() + "\n";
    json += "}\n";

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("no se puede escribir: " + path.string());
    out.write(json.data(), static_cast<std::streamsize>(json.size()));
    if (!out) throw std::runtime_error("error escribiendo: " + path.string());
}

void Tokenizer::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("no se puede leer: " + path.string());
    std::string content((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
    if (content.empty())
        throw std::runtime_error("archivo de tokenizer vacio: " + path.string());

    JsonValue root = JsonParser(content).parse_document();

    auto fmt = root.find("format");
    if (!fmt || fmt->type != JsonType::String || fmt->str != "numi_tokenizer_v1")
        throw std::runtime_error("formato de tokenizer no reconocido o incompatible");

    auto ver = root.find("version");
    if (!ver || ver->type != JsonType::Number || json_get_unsigned(*ver, "version") != 1)
        throw std::runtime_error("version de tokenizer no soportada");

    auto alg = root.find("algorithm");
    if (!alg || alg->type != JsonType::String || alg->str != "byte_level_bpe")
        throw std::runtime_error("algoritmo de tokenizer no soportado");

    config_ = TokenizerConfig{};
    if (auto v = root.find("min_frequency"))
        config_.min_frequency = json_get_unsigned(*v, "min_frequency");
    if (auto v = root.find("add_bos")) config_.add_bos = v->boolean;
    if (auto v = root.find("add_eos")) config_.add_eos = v->boolean;
    if (auto v = root.find("skip_special_tokens"))
        config_.skip_special_tokens = v->boolean;

    // Strings de tokens especiales (leidos, pero sus IDs se derivan del orden
    // en el vocabulario guardado).
    std::string bos_str, eos_str, pad_str, unk_str, mask_str, sep_str, cls_str;
    if (auto v = root.find("special_tokens")) {
        if (v->type != JsonType::Object)
            throw std::runtime_error("special_tokens debe ser un objeto");
        auto get_special = [&](const char* name, std::string& field) {
            auto mv = v->find(name);
            if (mv && mv->type == JsonType::String) field = mv->str;
        };
        get_special("bos", bos_str);
        get_special("eos", eos_str);
        get_special("pad", pad_str);
        get_special("unk", unk_str);
        get_special("mask", mask_str);
        get_special("sep", sep_str);
        get_special("cls", cls_str);
    }

    id_to_token_.clear();
    token_to_id_.clear();
    merges_.clear();
    result_id_.clear();
    pair_rank_.clear();
    bos_id_ = eos_id_ = pad_id_ = unk_id_ = mask_id_ = sep_id_ = cls_id_ = 0;
    byte_base_ = 0;

    // Leer vocabulario: el archivo guarda ids secuenciales desde 0.
    if (auto v = root.find("vocab")) {
        if (v->type != JsonType::Array)
            throw std::runtime_error("vocab debe ser un array");
        std::set<std::size_t> seen_ids;
        for (const auto& entry : v->array) {
            if (entry.type != JsonType::Array || entry.array.size() != 2)
                throw std::runtime_error("entrada de vocab invalida");
            std::size_t id = json_get_unsigned(entry.array[0], "id de vocab");
            if (!seen_ids.insert(id).second)
                throw std::runtime_error("id de vocab duplicado: " +
                                         std::to_string(id));
            if (id != id_to_token_.size())
                throw std::runtime_error("ids de vocab no secuenciales en: " +
                                         std::to_string(id));
            const JsonValue& bytes_arr = entry.array[1];
            if (bytes_arr.type != JsonType::Array)
                throw std::runtime_error("bytes de token invalidos");
            std::string bytes;
            bytes.reserve(bytes_arr.array.size());
            for (const auto& bv : bytes_arr.array) {
                std::size_t bv_ = json_get_unsigned(bv, "byte de vocab");
                if (bv_ > 255) throw std::runtime_error("byte fuera de rango");
                bytes.push_back(static_cast<char>(bv_));
            }
            id_to_token_.push_back(bytes);
            token_to_id_[bytes] = id;
        }
    }
    if (id_to_token_.empty())
        throw std::runtime_error("vocabulario vacio en el artefacto");

    // Derivar byte_base_ (id del byte 0) y comprobar los 256 bytes base.
    auto it0 = token_to_id_.find(std::string(1, static_cast<char>(0)));
    if (it0 == token_to_id_.end())
        throw std::runtime_error("falta el token del byte 0 en el vocabulario");
    byte_base_ = it0->second;
    for (std::size_t b = 0; b < 256; ++b) {
        std::string byte_token(1, static_cast<char>(b));
        auto it = token_to_id_.find(byte_token);
        if (it == token_to_id_.end() || it->second != byte_base_ + b)
            throw std::runtime_error("faltan o estan desalineados los bytes base");
    }

    // Asignar IDs de tokens especiales en el orden fijo de construccion,
    // deduplicando igual que en train(). Los IDs coinciden con su posicion en
    // el vocabulario (los especiales van al principio).
    config_.bos_token = bos_str;
    config_.eos_token = eos_str;
    config_.pad_token = pad_str;
    config_.unk_token = unk_str;
    config_.mask_token = mask_str;
    config_.sep_token = sep_str;
    config_.cls_token = cls_str;
    {
        std::set<std::string> seen;
        std::size_t next_id = 0;
        auto assign = [&](const std::string& tok, std::size_t& slot) {
            if (tok.empty()) return;
            if (!seen.insert(tok).second) {
                // Duplicado: reutiliza el id de la primera aparicion.
                slot = token_id(tok);
                return;
            }
            slot = next_id++;
        };
        assign(config_.bos_token, bos_id_);
        assign(config_.eos_token, eos_id_);
        assign(config_.pad_token, pad_id_);
        assign(config_.unk_token, unk_id_);
        assign(config_.mask_token, mask_id_);
        assign(config_.sep_token, sep_id_);
        assign(config_.cls_token, cls_id_);
    }
    // Verificar que cada ID especial apunta al token correcto del vocabulario.
    for (const std::pair<std::string*, std::size_t*> p :
         {std::pair<std::string*, std::size_t*>{&config_.bos_token, &bos_id_},
          std::pair<std::string*, std::size_t*>{&config_.eos_token, &eos_id_},
          std::pair<std::string*, std::size_t*>{&config_.pad_token, &pad_id_},
          std::pair<std::string*, std::size_t*>{&config_.unk_token, &unk_id_},
          std::pair<std::string*, std::size_t*>{&config_.mask_token, &mask_id_},
          std::pair<std::string*, std::size_t*>{&config_.sep_token, &sep_id_},
          std::pair<std::string*, std::size_t*>{&config_.cls_token, &cls_id_}}) {
        const std::string& tok = *p.first;
        std::size_t slot = *p.second;
        if (!tok.empty() &&
            (slot >= id_to_token_.size() || id_to_token_[slot] != tok))
            throw std::runtime_error("token especial desalineado en el vocabulario");
    }
    // Comprobacion real: byte_base_ == cantidad de tokens especiales distintos.
    {
        std::set<std::string> seen;
        std::size_t count = 0;
        for (const std::string* t :
             {&bos_str, &eos_str, &pad_str, &unk_str, &mask_str, &sep_str,
              &cls_str})
            if (!t->empty() && seen.insert(*t).second) ++count;
        if (byte_base_ != count)
            throw std::runtime_error("desalineacion entre tokens especiales y "
                                     "bytes base");
    }

    if (auto v = root.find("merges")) {
        if (v->type != JsonType::Array)
            throw std::runtime_error("merges debe ser un array");
        for (std::size_t r = 0; r < v->array.size(); ++r) {
            const JsonValue& m = v->array[r];
            if (m.type != JsonType::Array || m.array.size() != 2)
                throw std::runtime_error("fusion invalida en rango " +
                                         std::to_string(r));
            std::size_t a = json_get_unsigned(m.array[0], "fusion a");
            std::size_t b = json_get_unsigned(m.array[1], "fusion b");
            if (a >= id_to_token_.size() || b >= id_to_token_.size())
                throw std::runtime_error("fusion con id inexistente en rango " +
                                         std::to_string(r));
            std::string new_token = id_to_token_[a] + id_to_token_[b];
            // El token resultante ya existe en el vocabulario (se leyo en el
            // array vocab); recuperamos su id en lugar de insertar de nuevo.
            auto it = token_to_id_.find(new_token);
            if (it == token_to_id_.end())
                throw std::runtime_error("fusion produce token ausente del vocabulario");
            std::size_t new_id = it->second;
            merges_.push_back({a, b});
            result_id_.push_back(new_id);
            pair_rank_[{a, b}] = r;
        }
    }

    trained_ = true;
    validate();
}

} // namespace numi
