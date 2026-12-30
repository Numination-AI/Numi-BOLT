"""Numi-BOLT training model and reader for the native numi_tokenizer_v1 artifact.

The PyTorch training graph intentionally mirrors the C++20 inference graph in
include/numi/transformer.hpp and src/transformer.cpp. It starts from random
weights and exports the exact tensor names/shapes expected by the C++ loader.
"""
from __future__ import annotations

import hashlib
import heapq
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file


@dataclass
class BoltConfig:
    vocab_size: int
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    max_position_embeddings: int = 1024
    rms_norm_eps: float = 1.0e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    seed: int = 20261230

    def validate(self) -> None:
        if min(
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.max_position_embeddings,
        ) <= 0:
            raise ValueError("All model dimensions must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        head_dim = self.hidden_size // self.num_attention_heads
        if head_dim < 2 or head_dim % 2:
            raise ValueError("RoPE requires an even head dimension >= 2")
        if not self.rms_norm_eps > 0 or not self.rope_theta > 0:
            raise ValueError("RMSNorm epsilon and RoPE theta must be positive")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def runtime_json(self) -> dict[str, Any]:
        self.validate()
        # Flat, dependency-free schema consumed by numi::load_model_config().
        return {
            "model_type": "numi_bolt",
            "initialization": "random",
            "pretrained_weights": False,
            "seed": self.seed,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "max_sequence_length": self.max_position_embeddings,
            "rms_epsilon": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "rope_pairing": "interleaved",
            "tie_word_embeddings": self.tie_word_embeddings,
            "attention": "grouped_query_causal_global",
            "feed_forward": "swiglu",
            "matrix_layout": "input_output",
            "tokenizer_format": "numi_tokenizer_v1",
        }


class NumiTokenizer:
    """Fast reader/encoder for the C++ tokenizer's byte-level BPE artifact.

    Encoding follows tokenizer/tokenizer.cpp: repeatedly merge the currently
    available adjacent pair with the smallest learned rank; ties go leftmost.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        if data.get("format") != "numi_tokenizer_v1" or data.get("version") != 1:
            raise ValueError("Unsupported tokenizer artifact; expected numi_tokenizer_v1")
        if data.get("algorithm") != "byte_level_bpe":
            raise ValueError("Unsupported tokenizer algorithm")

        vocab_items = data.get("vocab")
        if not isinstance(vocab_items, list) or not vocab_items:
            raise ValueError("Tokenizer vocabulary is empty or malformed")
        self.vocab: list[bytes] = []
        for expected_id, entry in enumerate(vocab_items):
            if not isinstance(entry, list) or len(entry) != 2 or entry[0] != expected_id:
                raise ValueError(f"Non-sequential tokenizer vocabulary entry at {expected_id}")
            byte_values = entry[1]
            if not isinstance(byte_values, list) or any(
                not isinstance(value, int) or value < 0 or value > 255 for value in byte_values
            ):
                raise ValueError(f"Invalid byte sequence at tokenizer id {expected_id}")
            self.vocab.append(bytes(byte_values))

        self.token_to_id = {token: index for index, token in enumerate(self.vocab)}
        if len(self.token_to_id) != len(self.vocab):
            raise ValueError("Tokenizer vocabulary contains duplicate byte tokens")

        self.special_tokens: dict[str, str] = data.get("special_tokens", {})
        self.special_ids: dict[str, int] = {}
        for name, token in self.special_tokens.items():
            token_bytes = token.encode("utf-8")
            token_id = self._token_id(token_bytes)
            if token_id < 0:
                raise ValueError(f"Special token {name!r} is absent from vocabulary")
            self.special_ids[name] = token_id

        zero_id = self._token_id(bytes([0]))
        if zero_id < 0:
            raise ValueError("Tokenizer is missing byte fallback token 0")
        self.byte_base = zero_id
        for byte in range(256):
            if self._token_id(bytes([byte])) != self.byte_base + byte:
                raise ValueError("Tokenizer byte fallback ids are not contiguous")

        merge_items = data.get("merges", [])
        self.pair_to_rank: dict[tuple[int, int], int] = {}
        self.result_ids: list[int] = []
        for rank, pair in enumerate(merge_items):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"Malformed BPE merge at rank {rank}")
            left, right = pair
            if not (0 <= left < len(self.vocab) and 0 <= right < len(self.vocab)):
                raise ValueError(f"BPE merge {rank} references an invalid token id")
            result_id = self._token_id(self.vocab[left] + self.vocab[right])
            if result_id < 0:
                raise ValueError(f"BPE merge {rank} has no result token in vocabulary")
            key = (left, right)
            if key in self.pair_to_rank:
                raise ValueError(f"Duplicate BPE pair in merge table: {key}")
            self.pair_to_rank[key] = rank
            self.result_ids.append(result_id)

        self.bos_id = self.special_ids.get("bos")
        self.eos_id = self.special_ids.get("eos")
        if self.bos_id is None or self.eos_id is None:
            raise ValueError("BOLT training requires BOS and EOS special tokens")
        if len(self.vocab) != data.get("vocab_size"):
            raise ValueError("Tokenizer vocab_size does not match the stored vocabulary")

    def _token_id(self, token: bytes) -> int:
        return self.token_to_id.get(token, -1)

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        if raw:
            ids = [self.byte_base + value for value in raw]
            previous = list(range(-1, len(ids) - 1))
            following = list(range(1, len(ids) + 1))
            following[-1] = -1
            alive = [True] * len(ids)
            heap: list[tuple[int, int]] = []

            def push_pair(left_index: int) -> None:
                if left_index < 0 or not alive[left_index]:
                    return
                right_index = following[left_index]
                if right_index < 0 or not alive[right_index]:
                    return
                rank = self.pair_to_rank.get((ids[left_index], ids[right_index]))
                if rank is not None:
                    heapq.heappush(heap, (rank, left_index))

            for index in range(len(ids) - 1):
                push_pair(index)

            while heap:
                rank, left_index = heapq.heappop(heap)
                if not alive[left_index]:
                    continue
                right_index = following[left_index]
                if right_index < 0 or not alive[right_index]:
                    continue
                if self.pair_to_rank.get((ids[left_index], ids[right_index])) != rank:
                    continue
                ids[left_index] = self.result_ids[rank]
                alive[right_index] = False
                next_index = following[right_index]
                following[left_index] = next_index
                if next_index >= 0:
                    previous[next_index] = left_index
                push_pair(previous[left_index])
                push_pair(left_index)

            encoded: list[int] = []
            index = 0
            while index >= 0:
                if alive[index]:
                    encoded.append(ids[index])
                index = following[index]
        else:
            encoded = []

        if add_bos:
            encoded.insert(0, self.bos_id)
        if add_eos:
            encoded.append(self.eos_id)
        return encoded

    def decode(self, token_ids: list[int], *, skip_special: bool = False) -> str:
        special_id_set = set(self.special_ids.values())
        chunks: list[bytes] = []
        for token_id in token_ids:
            if token_id < 0 or token_id >= len(self.vocab):
                raise ValueError(f"Token id {token_id} is outside the vocabulary")
            if skip_special and token_id in special_id_set:
                continue
            chunks.append(self.vocab[token_id])
        return b"".join(chunks).decode("utf-8", errors="replace")


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + self.eps).to(dtype=x.dtype)
        return normalized * self.weight.to(dtype=x.dtype)


def apply_rope(x: torch.Tensor, theta: float) -> torch.Tensor:
    """Interleaved RoPE, matching numi::apply_rope in src/rope.cpp."""
    seq_len = x.shape[-2]
    head_dim = x.shape[-1]
    pair_ids = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
    inv_freq = torch.pow(torch.tensor(theta, device=x.device), -pair_ids / head_dim)
    positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    even = x[..., 0::2]
    odd = x[..., 1::2]
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class DecoderBlock(nn.Module):
    def __init__(self, config: BoltConfig):
        super().__init__()
        h = config.hidden_size
        kv_width = config.num_key_value_heads * config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.theta = config.rope_theta
        self.attention_norm = RMSNorm(h, config.rms_norm_eps)
        self.wq = nn.Linear(h, h, bias=False)
        self.wk = nn.Linear(h, kv_width, bias=False)
        self.wv = nn.Linear(h, kv_width, bias=False)
        self.wo = nn.Linear(h, h, bias=False)
        self.ffn_norm = RMSNorm(h, config.rms_norm_eps)
        self.w_gate = nn.Linear(h, config.intermediate_size, bias=False)
        self.w_up = nn.Linear(h, config.intermediate_size, bias=False)
        self.w_down = nn.Linear(config.intermediate_size, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, hidden = x.shape
        normalized = self.attention_norm(x)
        q = self.wq(normalized).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.wk(normalized).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(normalized).view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, self.theta)
        k = apply_rope(k, self.theta)
        repeat = self.num_heads // self.num_kv_heads
        if repeat != 1:
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, hidden)
        x = x + self.wo(attended)

        normalized = self.ffn_norm(x)
        gated = F.silu(self.w_gate(normalized)) * self.w_up(normalized)
        return x + self.w_down(gated)


class NumiBOLT(nn.Module):
    def __init__(self, config: BoltConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecoderBlock(config) for _ in range(config.num_hidden_layers)])
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = None if config.tie_word_embeddings else nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        self.apply(self._init_weights)
        with torch.no_grad():
            residual_std = 0.02 / (2 * config.num_hidden_layers) ** 0.5
            for layer in self.layers:
                nn.init.normal_(layer.wo.weight, mean=0.0, std=residual_std)
                nn.init.normal_(layer.w_down.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds max_position_embeddings")
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = self.final_norm(hidden)
        if self.lm_head is None:
            return F.linear(hidden, self.embedding.weight)
        return self.lm_head(hidden)


def export_cpp_checkpoint(model: NumiBOLT, output_dir: str | Path, tokenizer_path: str | Path) -> Path:
    """Export weights in the exact names and [in, out] layout expected by C++."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    tensors: dict[str, torch.Tensor] = {}

    def add(name: str, tensor: torch.Tensor, transpose: bool = False) -> None:
        value = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if transpose:
            value = value.t().contiguous()
        tensors[name] = value

    add("embedding.weight", raw_model.embedding.weight)
    add("final_norm.weight", raw_model.final_norm.weight)
    if raw_model.lm_head is not None:
        add("lm_head.weight", raw_model.lm_head.weight, transpose=True)
    for index, layer in enumerate(raw_model.layers):
        prefix = f"layers.{index}."
        add(prefix + "attention_norm.weight", layer.attention_norm.weight)
        add(prefix + "wq.weight", layer.wq.weight, transpose=True)
        add(prefix + "wk.weight", layer.wk.weight, transpose=True)
        add(prefix + "wv.weight", layer.wv.weight, transpose=True)
        add(prefix + "wo.weight", layer.wo.weight, transpose=True)
        add(prefix + "ffn_norm.weight", layer.ffn_norm.weight)
        add(prefix + "w_gate.weight", layer.w_gate.weight, transpose=True)
        add(prefix + "w_up.weight", layer.w_up.weight, transpose=True)
        add(prefix + "w_down.weight", layer.w_down.weight, transpose=True)

    weights_path = output / "model.safetensors"
    save_file(tensors, str(weights_path), metadata={"format": "numi_bolt_v1", "matrix_layout": "input_output"})
    config_path = output / "config.json"
    config_path.write_text(json.dumps(raw_model.config.runtime_json(), indent=2) + "\n", encoding="utf-8")
    tokenizer_src = Path(tokenizer_path)
    tokenizer_dst = output / "numi_tokenizer.json"
    if tokenizer_src.resolve() != tokenizer_dst.resolve():
        tokenizer_dst.write_bytes(tokenizer_src.read_bytes())
    manifest = {
        "model_type": "numi_bolt",
        "initialization": "random",
        "pretrained_weights": False,
        "config": "config.json",
        "weights": "model.safetensors",
        "tokenizer": "numi_tokenizer.json",
        "tokenizer_sha256": hashlib.sha256(tokenizer_dst.read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        "tensor_count": len(tensors),
        "matrix_layout": "[input_dim, output_dim]",
        "runtime_contract": "docs/MODEL_COMPATIBILITY_CONTRACT.md",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return weights_path
