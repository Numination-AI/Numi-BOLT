#!/usr/bin/env python3
"""Supervised instruction fine-tuning for Numi-BOLT (Chat and Coder share weights)."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from bolt import BoltConfig, NumiBOLT, NumiTokenizer, export_cpp_checkpoint
from chat_format import format_assistant_prefix, normalize_messages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Directory or JSONL file with messages or prompt/response")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--pretrained-checkpoint", required=True, help="Numi-BOLT pretraining last.pt (not third-party weights)")
    parser.add_argument("--out", default="runs/bolt-sft")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--val-steps", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--resume", default="")
    return parser.parse_args()


def setup_distributed() -> tuple[int, int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        if world > 1:
            torch.cuda.set_device(local_rank)
            dist.init_process_group("nccl", init_method="env://")
        device = torch.device("cuda", local_rank)
    else:
        if world > 1:
            raise RuntimeError("Multi-GPU SFT requires CUDA/NCCL")
        device = torch.device("cpu")
    return rank, world, local_rank, device


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if isinstance(record, dict):
                examples.append(record)
    return examples


def load_examples(data_arg: str) -> list[dict[str, Any]]:
    root = Path(data_arg)
    if not root.exists():
        raise FileNotFoundError(root)
    paths = [root] if root.is_file() else sorted(
        path for path in root.rglob("*") if path.suffix.lower() in {".jsonl", ".ndjson"}
    )
    examples: list[dict[str, Any]] = []
    for path in paths:
        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            examples.extend(read_jsonl(path))
    return examples


def encode_examples(records: list[dict[str, Any]], tokenizer: NumiTokenizer, seq_len: int) -> list[dict[str, list[int]]]:
    encoded: list[dict[str, list[int]]] = []
    for index, record in enumerate(records):
        try:
            context, answer = normalize_messages(record)
        except ValueError as exc:
            raise ValueError(f"Invalid SFT example #{index}: {exc}") from exc
        prefix_ids = tokenizer.encode(format_assistant_prefix(context), add_bos=True)
        target_ids = tokenizer.encode(answer + "\n", add_eos=True)
        if not target_ids:
            continue
        if len(target_ids) >= seq_len:
            target_ids = target_ids[: seq_len - 1]
            target_ids[-1] = tokenizer.eos_id
        prefix_budget = max(1, seq_len - len(target_ids))
        if len(prefix_ids) > prefix_budget:
            prefix_ids = prefix_ids[-prefix_budget:]
        sequence = prefix_ids + target_ids
        if len(sequence) < 2:
            continue
        input_ids = sequence[:-1]
        labels = [-100] * max(0, len(prefix_ids) - 1) + target_ids
        labels = labels[:len(input_ids)]
        if len(input_ids) > seq_len or len(labels) != len(input_ids):
            raise RuntimeError("Internal SFT sequence/label alignment error")
        if not any(label != -100 for label in labels):
            continue
        encoded.append({"input_ids": input_ids, "labels": labels})
    if len(encoded) < 2:
        raise ValueError("At least two valid SFT examples are required")
    return encoded


def collate(examples: list[dict[str, list[int]]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(item["input_ids"]) for item in examples)
    input_rows, label_rows = [], []
    for item in examples:
        missing = max_len - len(item["input_ids"])
        input_rows.append(item["input_ids"] + [pad_id] * missing)
        label_rows.append(item["labels"] + [-100] * missing)
    return (
        torch.tensor(input_rows, dtype=torch.long, device=device),
        torch.tensor(label_rows, dtype=torch.long, device=device),
    )


def get_batch(examples: list[dict[str, list[int]]], batch_size: int, pad_id: int, device: torch.device, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
    selected = [examples[rng.randrange(len(examples))] for _ in range(batch_size)]
    return collate(selected, pad_id, device)


def reduce_mean(value: torch.Tensor, world: int) -> torch.Tensor:
    value = value.detach().clone()
    if world > 1:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= world
    return value


def validate(model: torch.nn.Module, examples: list[dict[str, list[int]]], args: argparse.Namespace, tokenizer: NumiTokenizer, device: torch.device, rank: int, world: int) -> float:
    model.eval()
    rng = random.Random(args.seed + 10000 + rank)
    losses = []
    with torch.no_grad():
        for _ in range(args.val_steps):
            x, labels = get_batch(examples, args.batch_size, tokenizer.special_ids.get("pad", 0), device, rng)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
            losses.append(loss.detach())
    mean = reduce_mean(torch.stack(losses).mean(), world)
    model.train()
    return float(mean.item())


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, scaler: Any, step: int, config: BoltConfig, best_val: float, args: argparse.Namespace) -> None:
    raw = model.module if hasattr(model, "module") else model
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "step": step,
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": config.__dict__,
        "best_val_loss": best_val,
        "args": vars(args),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }, tmp)
    os.replace(tmp, path)


def main() -> None:
    args = parse_args()
    if min(args.steps, args.seq_len, args.batch_size, args.grad_accum, args.val_steps) <= 0:
        raise ValueError("Training dimensions and step counts must be positive")
    if not 0.0 < args.val_fraction < 0.5:
        raise ValueError("val-fraction must be in (0, 0.5)")
    rank, world, local_rank, device = setup_distributed()
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = NumiTokenizer(args.tokenizer)
    checkpoint = torch.load(args.pretrained_checkpoint, map_location="cpu", weights_only=False)
    config = BoltConfig(**checkpoint["config"])
    if config.vocab_size != len(tokenizer.vocab):
        raise ValueError("The pretraining checkpoint and SFT tokenizer vocab sizes differ")
    if config.max_position_embeddings < args.seq_len:
        raise ValueError("SFT seq-len exceeds the pretraining model's max_position_embeddings")

    all_examples = encode_examples(load_examples(args.data), tokenizer, args.seq_len)
    random.Random(args.seed).shuffle(all_examples)
    val_count = max(1, int(len(all_examples) * args.val_fraction))
    val_examples = all_examples[:val_count]
    train_examples = all_examples[val_count:]
    if len(train_examples) < 1:
        raise ValueError("Not enough examples after validation split")

    model = NumiBOLT(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    if world > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                                  weight_decay=args.weight_decay, fused=(device.type == "cuda"))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=SCALER_ENABLED)
    start_step, best_val = 0, float("inf")
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state.get("config") != config.__dict__:
            raise ValueError("SFT resume checkpoint architecture mismatch")
        raw = model.module if hasattr(model, "module") else model
        raw.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        if "scaler_state" in state:
            scaler.load_state_dict(state["scaler_state"])
        start_step = int(state["step"])
        best_val = float(state.get("best_val_loss", best_val))

    pad_id = tokenizer.special_ids.get("pad", 0)
    start_time = time.time()
    model.train()
    for step in range(start_step, args.steps):
        if step < args.warmup_steps:
            lr = args.lr * (step + 1) / max(1, args.warmup_steps)
        else:
            progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
            cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi)).item())
            lr = args.lr * (0.1 + 0.9 * cosine)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        running_loss = torch.zeros((), device=device)
        for micro in range(args.grad_accum):
            batch_seed = args.seed + rank * 1_000_003 + step * args.grad_accum + micro
            rng = random.Random(batch_seed)
            x, labels = get_batch(train_examples, args.batch_size, pad_id, device, rng)
            sync = model.no_sync() if isinstance(model, DDP) and micro < args.grad_accum - 1 else torch.enable_grad()
            with sync:
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16,
                    enabled=device.type == "cuda",
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
                    scaled_loss = loss / args.grad_accum
                scaler.scale(scaled_loss).backward()
            running_loss += loss.detach() / args.grad_accum
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        running_loss = reduce_mean(running_loss, world)
        completed = step + 1
        if completed % 10 == 0 and rank == 0:
            elapsed = max(1e-6, time.time() - start_time)
            print(f"sft step {completed}/{args.steps} loss={running_loss.item():.4f} lr={lr:.3e} {completed / elapsed:.2f} steps/s")
        if completed % args.val_every == 0 or completed == args.steps:
            val_loss = validate(model, val_examples, args, tokenizer, device, rank, world)
            if rank == 0:
                print(f"SFT validation step {completed}: loss={val_loss:.4f}")
                raw = model.module if hasattr(model, "module") else model
                if val_loss < best_val:
                    best_val = val_loss
                    export_cpp_checkpoint(raw, out / "best", args.tokenizer)
                save_checkpoint(out / "last_sft.pt", model, optimizer, scaler, completed, config, best_val, args)
            if world > 1:
                dist.barrier()
        elif completed % args.save_every == 0:
            if rank == 0:
                raw = model.module if hasattr(model, "module") else model
                save_checkpoint(out / "last_sft.pt", model, optimizer, completed, config, best_val, args)
                export_cpp_checkpoint(raw, out / "latest", args.tokenizer)
            if world > 1:
                dist.barrier()

    if rank == 0:
        raw = model.module if hasattr(model, "module") else model
        export_cpp_checkpoint(raw, out / "final", args.tokenizer)
        save_checkpoint(out / "last_sft.pt", model, optimizer, scaler, args.steps, config, best_val, args)
        print(f"SFT complete. Best validation loss: {best_val:.4f}")
        print(f"C++ checkpoint: {out / 'final' / 'model.safetensors'}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
