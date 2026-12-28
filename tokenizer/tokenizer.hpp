#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace numi {

class Tokenizer {
public:
    explicit Tokenizer(std::vector<std::string> vocabulary,
                       std::string unknown_token = "unknown_token");

    std::vector<std::size_t> encode(const std::string& text) const;
    std::string decode(const std::vector<std::size_t>& ids) const;
    std::size_t vocabulary_size() const noexcept;
    std::size_t unknown_id() const noexcept;

private:
    static std::string normalize(std::string text);

    std::vector<std::string> vocabulary_;
    std::unordered_map<std::string, std::size_t> ids_;
    std::size_t unknown_id_{0};
};

} // namespace numi
