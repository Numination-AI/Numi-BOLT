#!/usr/bin/env python3
"""Generate sample Chat/Coder responses from a Numi-BOLT training checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from bolt import BoltConfig, NumiBOLT, NumiTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Numi-BOLT last.pt or last_sft.pt")
    parser.add_argument("--tokenizer", required=True, help="Matching numi_tokenizer.json")
    parser.add_argument("--mode", choices=("chat", "coder"), default="chat")
    parser.add_argument("--prompt", default="", help="Prompt; omit to enter an interactive loop")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int,
                      top_p: float, generator: torch.Generator) -> int:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scores = logits.float() / temperature
    if top_k > 0:
        top_k = min(top_k, scores.numel())
        threshold = torch.topk(scores, top_k).values[-1]
        scores = scores.masked_fill(scores < threshold, float("-inf"))
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        sorted_probabilities = torch.softmax(sorted_scores, dim=-1)
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        remove = cumulative - sorted_probabilities >= top_p
        remove[0] = False
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(scores, float("-inf"))
        filtered.scatter_(0, sorted_indices, sorted_scores)
        scores = filtered
    probabilities = torch.softmax(scores, dim=-1)
    if not torch.isfinite(probabilities).all() or probabilities.sum() <= 0:
        return int(torch.argmax(logits).item())
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


@torch.inference_mode()
def generate_response(model: NumiBOLT, tokenizer: NumiTokenizer, prompt: str,
                      mode: str, max_new_tokens: int, temperature: float,
                      top_k: int, top_p: float, seed: int,
                      device: torch.device) -> str:
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if mode == "coder":
        system = (
            "You are Numi Coder. Solve programming tasks accurately. "
            "Explain assumptions, write complete code when requested, and do not invent APIs."
        )
    else:
        system = (
            "You are Numi, a helpful and accurate assistant. "
            "Answer clearly, admit uncertainty, and follow the user's language."
        )
    formatted = f"System:\n{system}\nUser:\n{prompt}\nAssistant:\n"
    token_ids = tokenizer.encode(formatted, add_bos=True)
    maximum = model.config.max_position_embeddings
    if len(token_ids) >= maximum:
        keep = maximum - max_new_tokens
        if keep < 2:
            raise ValueError("max_new_tokens leaves no room for a prompt in the model context")
        token_ids = token_ids[:1] + token_ids[-(keep - 1):]
    allowed = maximum - len(token_ids)
    count = min(max_new_tokens, allowed)
    if count <= 0:
        raise ValueError("Prompt already fills the model context; shorten the prompt")

    generator = torch.Generator(device=device.type).manual_seed(seed)
    sequence = list(token_ids)
    model.eval()
    for _ in range(count):
        input_ids = torch.tensor([sequence], dtype=torch.long, device=device)
        logits = model(input_ids)[0, -1, :]
        next_id = sample_next_token(logits, temperature, top_k, top_p, generator)
        sequence.append(next_id)
        if tokenizer.eos_id is not None and next_id == tokenizer.eos_id:
            break
    generated = sequence[len(token_ids):]
    visible = []
    for token_id in generated:
        if token_id == tokenizer.eos_id:
            break
        visible.append(token_id)
    return tokenizer.decode(visible, skip_special=True)


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    tokenizer = NumiTokenizer(args.tokenizer)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = BoltConfig(**checkpoint["config"])
    if config.vocab_size != len(tokenizer.vocab):
        raise ValueError("Checkpoint vocabulary size does not match the supplied tokenizer")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA GPU is available")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    model = NumiBOLT(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    def answer(prompt: str) -> None:
        output = generate_response(
            model, tokenizer, prompt, args.mode, args.max_new_tokens,
            args.temperature, args.top_k, args.top_p, args.seed, device,
        )
        print(f"Numi-{args.mode.title()}: {output}\n")

    if args.prompt:
        answer(args.prompt)
        return
    print(f"Numi-BOLT {args.mode} evaluator on {device}. Type /exit to stop.")
    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt == "/exit":
            break
        if prompt:
            answer(prompt)


if __name__ == "__main__":
    main()
