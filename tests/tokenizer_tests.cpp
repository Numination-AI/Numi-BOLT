#include "tokenizer/tokenizer.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAILED: " << message << '\n'; std::exit(EXIT_FAILURE); }
}

} // namespace

int main() {
    try {
        // Dedup by first-seen order; unknown token appended when absent.
        numi::Tokenizer a({"hola", "mundo", "hola", "numi"});
        require(a.vocabulary_size() == 4, "dedup preserves first-seen order and appends unknown token");
        require(a.unknown_id() == 3, "unknown token id is last");
        require(a.encode("hola mundo") == std::vector<std::size_t>({0, 1}), "encode known words");
        require(a.encode("hola bolt") == std::vector<std::size_t>({0, 3}), "unknown word maps to unknown id");
        require(a.decode({0, 1}) == "hola mundo", "decode round trip");
        require(a.decode({3}) == "unknown_token", "decode known unknown id");
        require(a.decode({5}) == "unknown_token", "decode out-of-range id maps to unknown");
        require(a.decode({}).empty(), "decode empty is empty");
        require(a.encode("").empty(), "encode empty is empty");

        // Unknown token present in the vocabulary is not duplicated.
        numi::Tokenizer b({"uno", "dos", "unknown_token"});
        require(b.vocabulary_size() == 3, "unknown token present is not appended");
        require(b.unknown_id() == 2, "unknown token id matches vocabulary position");

        // ASCII lowercasing is applied to both vocabulary and input.
        numi::Tokenizer c({"HOLA", "Mundo"});
        require(c.vocabulary_size() == 3, "vocabulary normalized to lowercase plus unknown token");
        require(c.encode("HOLA mundo") == std::vector<std::size_t>({0, 1}), "input normalized to lowercase");
        require(c.decode({0, 1}) == "hola mundo", "decode returns normalized tokens");

        // Empty tokens after normalization are skipped.
        numi::Tokenizer d({"  ", "", "ok"});
        require(d.vocabulary_size() == 3, "empty string token skipped, whitespace-only token kept plus unknown");
        require(d.encode("ok") == std::vector<std::size_t>({1}), "non-empty token encodes after skipped empties");

        // Non-ASCII bytes pass through byte-wise; a full multibyte token is stored as one entry.
        numi::Tokenizer e({"caf\u00e9", "ni\u00f1o"});
        require(e.vocabulary_size() == 3, "non-ascii tokens stored plus unknown token");
        require(e.encode("caf\u00e9 ni\u00f1o") == std::vector<std::size_t>({0, 1}), "non-ascii encode");
        require(e.decode({0, 1}) == "caf\u00e9 ni\u00f1o", "non-ascii decode round trip");

        // Out-of-range id maps to unknown token (existing behavior, not an exception).
        numi::Tokenizer f({"x"});
        require(f.decode({5}) == "unknown_token", "out of range decode maps to unknown");

        // Multiple unknown words all map to the same id.
        const auto ids = a.encode("foo bar baz");
        require(ids.size() == 3, "three unknown words");
        require(ids[0] == 3 && ids[1] == 3 && ids[2] == 3, "all unknown words share unknown id");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "Tokenizer tests passed\n";
    return EXIT_SUCCESS;
}
