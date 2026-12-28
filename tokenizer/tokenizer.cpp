#include "tokenizer.hpp"

#include <sstream>
#include <utility>

namespace numi {

Tokenizer::Tokenizer(std::vector<std::string> vocabulary,
                     std::string unknown_token) {
    for (auto& token : vocabulary) {
        token = normalize(std::move(token));
        if (token.empty() || ids_.contains(token)) {
            continue;
        }
        const auto id = vocabulary_.size();
        ids_.emplace(token, id);
        vocabulary_.push_back(std::move(token));
    }

    unknown_token = normalize(std::move(unknown_token));
    const auto found = ids_.find(unknown_token);
    if (found != ids_.end()) {
        unknown_id_ = found->second;
    } else {
        unknown_id_ = vocabulary_.size();
        ids_.emplace(unknown_token, unknown_id_);
        vocabulary_.push_back(std::move(unknown_token));
    }
}

std::string Tokenizer::normalize(std::string text) {
    for (char& ch : text) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return text;
}

std::vector<std::size_t> Tokenizer::encode(const std::string& text) const {
    std::istringstream input(normalize(text));
    std::vector<std::size_t> result;
    std::string token;

    while (input >> token) {
        const auto found = ids_.find(token);
        result.push_back(found == ids_.end() ? unknown_id_ : found->second);
    }
    return result;
}

std::string Tokenizer::decode(const std::vector<std::size_t>& ids) const {
    std::string result;
    for (const auto id : ids) {
        if (!result.empty()) result += ' ';
        result += id < vocabulary_.size() ? vocabulary_[id] : "unknown_token";
    }
    return result;
}

std::size_t Tokenizer::vocabulary_size() const noexcept {
    return vocabulary_.size();
}

std::size_t Tokenizer::unknown_id() const noexcept {
    return unknown_id_;
}

} // namespace numi
