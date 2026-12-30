#include "numi/config_io.hpp"
#include "numi/inference.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Turn {
    std::string user;
    std::string assistant;
};

std::string make_prompt(const std::string& system_prompt, const std::vector<Turn>& history,
                        const std::string& user_text) {
    std::string prompt = "System:\n" + system_prompt + "\n";
    for (const auto& turn : history) {
        prompt += "User:\n" + turn.user + "\n";
        prompt += "Assistant:\n" + turn.assistant + "\n";
    }
    prompt += "User:\n" + user_text + "\nAssistant:\n";
    return prompt;
}

std::string decode_answer(const numi::Tokenizer& tokenizer, const std::vector<std::size_t>& ids) {
    std::vector<std::size_t> visible;
    visible.reserve(ids.size());
    for (const std::size_t id : ids) {
        if (id == tokenizer.eos_id()) break;
        if (!tokenizer.is_special_id(id)) visible.push_back(id);
    }
    return tokenizer.decode(visible);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0]
                  << " CONFIG.json MODEL.safetensors numi_tokenizer.json\n";
        return 2;
    }

    try {
        const numi::ModelConfig config = numi::load_model_config(argv[1]);
        numi::Tokenizer tokenizer;
        tokenizer.load(argv[3]);
        if (tokenizer.vocab_size() != config.vocab_size)
            throw std::runtime_error("tokenizer vocabulary does not match model vocab_size");

        numi::Model model = numi::Model::load(argv[2], config);
        std::vector<Turn> history;
        std::mt19937_64 seed_source(std::random_device{}());
        bool coder_mode = false;

        std::cout << "Numi-BOLT ready. Commands: /coder, /chat, /reset, /exit\n";
        std::string input;
        while (std::cout << (coder_mode ? "Numi-Coder> " : "Numi> ") && std::getline(std::cin, input)) {
            if (input == "/exit") break;
            if (input == "/reset") {
                history.clear();
                std::cout << "Conversation reset.\n";
                continue;
            }
            if (input == "/coder") {
                coder_mode = true;
                history.clear();
                std::cout << "Coder mode enabled.\n";
                continue;
            }
            if (input == "/chat") {
                coder_mode = false;
                history.clear();
                std::cout << "Chat mode enabled.\n";
                continue;
            }
            if (input.empty()) continue;

            const std::string system_prompt = coder_mode
                ? "You are Numi Coder. Solve programming tasks accurately. Explain assumptions, write complete code when requested, and do not invent APIs."
                : "You are Numi, a helpful, accurate assistant. Answer clearly, admit uncertainty, and follow the user's language.";
            const std::string prompt_text = make_prompt(system_prompt, history, input);
            std::vector<std::size_t> prompt_ids = tokenizer.encode(prompt_text);
            prompt_ids.insert(prompt_ids.begin(), tokenizer.bos_id());
            if (config.max_sequence_length < 2)
                throw std::runtime_error("model context length must be at least two tokens");
            if (prompt_ids.size() >= config.max_sequence_length) {
                const std::size_t keep = config.max_sequence_length - 2;
                prompt_ids.erase(prompt_ids.begin() + 1,
                                 prompt_ids.end() - static_cast<std::ptrdiff_t>(keep));
            }
            const std::size_t remaining = config.max_sequence_length - prompt_ids.size();
            if (remaining == 0) {
                std::cout << "Context window is full; use /reset.\n";
                continue;
            }

            numi::GenerationConfig generation;
            generation.max_new_tokens = std::min<std::size_t>(256, remaining);
            generation.eos_token_id = tokenizer.eos_id();
            generation.greedy = false;
            generation.sampling.temperature = 0.7F;
            generation.sampling.top_k = 40;
            generation.sampling.top_p = 0.9F;
            generation.sampling.seed = seed_source();

            const std::vector<std::size_t> answer_ids = model.generate(prompt_ids, generation);
            const std::string answer = decode_answer(tokenizer, answer_ids);
            std::cout << answer << "\n";
            history.push_back(Turn{input, answer});
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "numi_chat: " << error.what() << '\n';
        return 1;
    }
}
