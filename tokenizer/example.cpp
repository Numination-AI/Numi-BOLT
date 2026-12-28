#include "tokenizer.hpp"

#include <iostream>
#include <string>
#include <vector>

int main() {
    numi::Tokenizer tokenizer({"hola", "mundo", "numi", "bolt"});
    const std::string input = "Hola mundo";

    const auto ids = tokenizer.encode(input);
    std::cout << "IDs:";
    for (const auto id : ids) std::cout << ' ' << id;
    std::cout << "\nTexto: " << tokenizer.decode(ids) << '\n';
    return 0;
}
