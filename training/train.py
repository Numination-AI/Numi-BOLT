#!/usr/bin/env python3
"""Train Numi-BOLT from random initialization on one or more CUDA GPUs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from bolt import BoltConfig, NumiBOLT, NumiTokenizer, export_cpp_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Text file, JSONL file, or directory of text/JSONL files")
    parser.add_argument("--tokenizer", required=True, help="Native numi_tokenizer_v1 JSON artifact")
    parser.add_argument("--out", default="runs/bolt-kaggle", help="Output/checkpoint directory")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1, help="Per GPU micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--intermediate", type=int, default=1408)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-steps", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--resume", default="", help="Training checkpoint (.pt) to resume")
    parser.add_argument("--max-docs", type=int, default=0, help="Optional cap for quick smoke tests; 0 means all")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser.parse_args()


def setup_distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        if world_size > 1:
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device("cuda", local_rank)
    else:
        if world_size > 1:
            raise RuntimeError("Multi-process training requires CUDA/NCCL")
        device = torch.device("cpu")
    return rank, world_size, local_rank, device


def is_main(rank: int) -> bool:
    return rank == 0


def barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def all_reduce_mean(value: torch.Tensor, world_size: int) -> torch.Tensor:
    value = value.detach().clone()
    if world_size > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= world_size
    return value


def extract_text(record: object) -> str:
    if isinstance(record, str):
        return record
    if not isinstance(record, dict):
        return ""
    for key in ("text", "content", "document", "body"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    messages = record.get("messages") or record.get("conversations")
    if isinstance(messages, list):
        parts = []
        for message in messages:
            if isinstance(message, dict):
                text = message.get("content") or message.get("value") or message.get("text")
                if isinstance(text, str) and text.strip():
                    role = message.get("role") or message.get("from") or ""
                    parts.append(f"{role}: {text}".strip())
        return "\n".join(parts)
    return ""


def load_documents(data_path: str, max_docs: int = 0) -> list[str]:
    root = Path(data_path)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path not found: {root}")
    paths = [root] if root.is_file() else sorted(
        path for path in root.rglob("*") if path.suffix.lower() in {".txt", ".jsonl", ".ndjson"}
    )
    if not paths:
        raise ValueError("No .txt, .jsonl or .ndjson files found in --data")
    documents: list[str] = []
    for path in paths:
        suffix = path.suffix.lower()
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            if suffix in {".jsonl", ".ndjson"}:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
                    text = extract_text(record)
                    if text.strip():
                        documents.append(text)
            else:
                # Treat non-empty lines as documents. This lets a single
                # large TXT file participate in the train/validation split.
                for line in handle:
                    document = line.strip()
                    if document:
                        documents.append(document)
        if max_docs and len(documents) >= max_docs:
            return documents[:max_docs]
    documents = [doc.strip() for doc in documents if doc and doc.strip()]
    if len(documents) < 2:
        raise ValueError("At least two non-empty documents are required for a train/validation split")
    return documents


def token_cache_paths(documents: list[str], tokenizer: NumiTokenizer, output: Path) -> tuple[Path, Path, Path, str]:
    cache = output / "token_cache"
    source_digest = hashlib.sha256()
    for doc in documents:
        source_digest.update(doc.encode("utf-8"))
        source_digest.update(b"\0")
    corpus_hash = source_digest.hexdigest()
    key = hashlib.sha256((corpus_hash + tokenizer.sha256).encode()).hexdigest()[:20]
    return cache / f"train-{key}.bin", cache / f"val-{key}.bin", cache / f"{key}.json", corpus_hash


def write_token_cache(documents: list[str], tokenizer: NumiTokenizer, output: Path, val_fraction: float, seed: int) -> tuple[Path, Path]:
    if not 0.0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be in (0, 0.5)")
    cache = output / "token_cache"
    cache.mkdir(parents=True, exist_ok=True)
    train_path, val_path, metadata_path, corpus_hash = token_cache_paths(documents, tokenizer, output)
    if train_path.exists() and val_path.exists() and metadata_path.exists():
        return train_path, val_path

    indices = list(range(len(documents)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, int(len(indices) * val_fraction))
    val_indices = set(indices[:val_count])
    train_tmp = train_path.with_suffix(".tmp")
    val_tmp = val_path.with_suffix(".tmp")
    total_train = total_val = 0
    with train_tmp.open("wb") as train_file, val_tmp.open("wb") as val_file:
        for index, doc in enumerate(documents):
            encoded = tokenizer.encode(doc, add_bos=True, add_eos=True)
            if not encoded:
                continue
            array = np.asarray(encoded, dtype=np.uint32)
            target = val_file if index in val_indices else train_file
            target.write(array.tobytes())
            if index in val_indices:
                total_val += len(array)
            else:
                total_train += len(array)
    if total_train < 3 or total_val < 3:
        raise ValueError("Not enough tokens after tokenization; add more text to the corpus")
    os.replace(train_tmp, train_path)
    os.replace(val_tmp, val_path)
    metadata_path.write_text(json.dumps({
        "documents": len(documents),
        "train_tokens": total_train,
        "validation_tokens": total_val,
        "tokenizer_sha256": tokenizer.sha256,
        "corpus_sha256": corpus_hash,
    }, indent=2) + "\n", encoding="utf-8")
    return train_path, val_path


@lru_cache(maxsize=4)
def open_token_memmap(path_string: str) -> np.memmap:
    return np.memmap(path_string, dtype=np.uint32, mode="r")


def get_batch(tokens_path: Path, seq_len: int, batch_size: int, device: torch.device, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = open_token_memmap(str(tokens_path.resolve()))
    max_start = len(tokens) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Tokenized split {tokens_path} is too short for seq_len={seq_len}")
    starts = torch.randint(0, max_start, (batch_size,), generator=rng).tolist()
    x_np = np.stack([tokens[start:start + seq_len].astype(np.int64) for start in starts])
    y_np = np.stack([tokens[start + 1:start + seq_len + 1].astype(np.int64) for start in starts])
    x = torch.from_numpy(x_np).to(device=device, dtype=torch.long, non_blocking=True)
    y = torch.from_numpy(y_np).to(device=device, dtype=torch.long, non_blocking=True)
    return x, y


def learning_rate(step: int, args: argparse.Namespace) -> float:
    if step < args.warmup_steps:
        return args.lr * (step + 1) / max(1, args.warmup_steps)
    progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate(model: torch.nn.Module, val_path: Path, args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> float:
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 90000 + rank)
    losses = []
    for _ in range(args.val_steps):
        x, y = get_batch(val_path, args.seq_len, args.batch_size, device, generator)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16,
            enabled=device.type == "cuda",
        ):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.detach())
    mean_loss = torch.stack(losses).mean()
    mean_loss = all_reduce_mean(mean_loss, world_size)
    model.train()
    return float(mean_loss.item())


def save_training_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, scaler: Any, step: int, args: argparse.Namespace, config: BoltConfig, best_val: float) -> None:
    raw_model = model.module if hasattr(model, "module") else model
    payload = {
        "step": step,
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": config.__dict__,
        "args": vars(args),
        "best_val_loss": best_val,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main() -> None:
    args = parse_args()
    if args.steps <= 0 or args.seq_len <= 1 or args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("steps, batch-size and grad-accum must be positive; seq-len must exceed 1")
    rank, world_size, local_rank, device = setup_distributed()
    output = Path(args.out)
    if is_main(rank):
        output.mkdir(parents=True, exist_ok=True)
    barrier(world_size)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tokenizer = NumiTokenizer(args.tokenizer)
    config = BoltConfig(
        vocab_size=len(tokenizer.vocab),
        hidden_size=args.hidden,
        intermediate_size=args.intermediate,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        max_position_embeddings=args.seq_len,
        seed=args.seed,
    )
    config.validate()

    documents = load_documents(args.data, args.max_docs)
    train_path, val_path, _, _ = token_cache_paths(documents, tokenizer, output)
    if is_main(rank):
        write_token_cache(documents, tokenizer, output, args.val_fraction, args.seed)
    barrier(world_size)
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Token cache was not created by rank 0")

    model = NumiBOLT(config).to(device)
    if is_main(rank):
        print(f"Numi-BOLT: {sum(p.numel() for p in model.parameters()):,} parameters (random init)")
        print(f"World size: {world_size}; effective tokens/update: {args.batch_size * args.grad_accum * world_size * args.seq_len:,}")
        print(f"Tokenizer: {len(tokenizer.vocab):,} tokens; SHA256 {tokenizer.sha256}")

    if args.gradient_checkpointing:
        from torch.utils.checkpoint import checkpoint
        def checkpointed_forward(input_ids: torch.Tensor) -> torch.Tensor:
            hidden = model.embedding(input_ids)
            for block in model.layers:
                hidden = checkpoint(block, hidden, use_reentrant=False)
            hidden = model.final_norm(hidden)
            return F.linear(hidden, model.embedding.weight) if model.lm_head is None else model.lm_head(hidden)
        model.forward = checkpointed_forward  # type: ignore[method-assign]

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
    raw_model = model.module if hasattr(model, "module") else model

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
        weight_decay=args.weight_decay, fused=(device.type == "cuda"),
    )
    use_fp16_scaler = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=SCALER_ENABLED)
    start_step = 0
    best_val = float("inf")
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint_data = torch.load(resume_path, map_location="cpu", weights_only=False)
        if checkpoint_data.get("config") != config.__dict__:
            raise ValueError("Resume checkpoint model config does not match current CLI arguments")
        raw_model.load_state_dict(checkpoint_data["model"], strict=True)
        optimizer.load_state_dict(checkpoint_data["optimizer"])
        if "scaler_state" in checkpoint_data:
            scaler.load_state_dict(checkpoint_data["scaler_state"])
        start_step = int(checkpoint_data["step"])
        best_val = float(checkpoint_data.get("best_val_loss", best_val))
        if "torch_rng_state" in checkpoint_data:
            torch.set_rng_state(checkpoint_data["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint_data.get("cuda_rng_state_all"):
            try:
                torch.cuda.set_rng_state_all(checkpoint_data["cuda_rng_state_all"])
            except RuntimeError:
                pass
        if is_main(rank):
            print(f"Resumed at step {start_step}")

    model.train()
    start_time = time.time()
    for step in range(start_step, args.steps):
        lr = learning_rate(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        running_loss = torch.zeros((), device=device)

        for micro_step in range(args.grad_accum):
            batch_seed = args.seed + rank * 1_000_003 + step * args.grad_accum + micro_step
            train_rng = torch.Generator(device="cpu").manual_seed(batch_seed)
            x, y = get_batch(train_path, args.seq_len, args.batch_size, device, train_rng)
            sync_context = model.no_sync() if isinstance(model, DDP) and micro_step < args.grad_accum - 1 else torch.enable_grad()
            with sync_context:
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16,
                    enabled=device.type == "cuda",
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                    scaled_loss = loss / args.grad_accum
                scaler.scale(scaled_loss).backward()
            running_loss += loss.detach() / args.grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        running_loss = all_reduce_mean(running_loss, world_size)
        completed_step = step + 1

        if completed_step % 10 == 0 and is_main(rank):
            elapsed = max(1e-6, time.time() - start_time)
            print(f"step {completed_step:>7}/{args.steps} | loss {running_loss.item():.4f} | lr {lr:.3e} | {completed_step / elapsed:.2f} steps/s")

        if completed_step % args.val_every == 0 or completed_step == args.steps:
            val_loss = evaluate(model, val_path, args, device, rank, world_size)
            if is_main(rank):
                print(f"validation step {completed_step}: loss={val_loss:.4f}")
                if val_loss < best_val:
                    best_val = val_loss
                    export_cpp_checkpoint(raw_model, output / "best", args.tokenizer)
                save_training_checkpoint(output / "last.pt", model, optimizer, scaler, completed_step, args, config, best_val)
            barrier(world_size)
        elif completed_step % args.save_every == 0:
            if is_main(rank):
                save_training_checkpoint(output / "last.pt", model, optimizer, completed_step, args, config, best_val)
                export_cpp_checkpoint(raw_model, output / "latest", args.tokenizer)
            barrier(world_size)

    if is_main(rank):
        export_cpp_checkpoint(raw_model, output / "final", args.tokenizer)
        save_training_checkpoint(output / "last.pt", model, optimizer, scaler, args.steps, args, config, best_val)
        print(f"Training complete. Best validation loss: {best_val:.4f}")
        print(f"C++-compatible checkpoint: {output / 'final' / 'model.safetensors'}")
    barrier(world_size)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
