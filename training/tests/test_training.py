import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file

TRAINING_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING_DIR))

from bolt import BoltConfig, NumiBOLT, NumiTokenizer, export_cpp_checkpoint
from sft import encode_examples
from evaluate import generate_response


def write_test_tokenizer(path: Path) -> None:
    special = ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>", "<|mask|>", "<|sep|>", "<|cls|>"]
    vocab = []
    for token_id, token in enumerate(special):
        vocab.append([token_id, list(token.encode("utf-8"))])
    byte_base = len(special)
    for value in range(256):
        vocab.append([byte_base + value, [value]])
    merges = [[byte_base + ord("a"), byte_base + ord("b")]]
    vocab.append([len(vocab), [ord("a"), ord("b")]])
    artifact = {
        "format": "numi_tokenizer_v1",
        "version": 1,
        "algorithm": "byte_level_bpe",
        "vocab_size": len(vocab),
        "min_frequency": 2,
        "add_bos": False,
        "add_eos": False,
        "skip_special_tokens": False,
        "special_tokens": {
            "bos": special[0], "eos": special[1], "pad": special[2],
            "unk": special[3], "mask": special[4], "sep": special[5], "cls": special[6],
        },
        "vocab": vocab,
        "merges": merges,
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")


class TrainingTests(unittest.TestCase):
    def test_tokenizer_round_trip_and_merge(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "numi_tokenizer.json"
            write_test_tokenizer(path)
            tokenizer = NumiTokenizer(path)
            ids = tokenizer.encode("ab café", add_bos=True, add_eos=True)
            self.assertEqual(ids[0], tokenizer.bos_id)
            self.assertEqual(ids[-1], tokenizer.eos_id)
            self.assertEqual(tokenizer.decode(ids[1:-1]), "ab café")
            self.assertEqual(tokenizer.decode(tokenizer.encode("🚀")), "🚀")

    def test_model_backward_and_cpp_export_contract(self):
        torch.manual_seed(7)
        config = BoltConfig(
            vocab_size=264, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=32,
        )
        model = NumiBOLT(config)
        input_ids = torch.randint(0, config.vocab_size, (2, 12))
        logits = model(input_ids)
        self.assertEqual(tuple(logits.shape), (2, 12, config.vocab_size))
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, config.vocab_size),
            input_ids[:, 1:].reshape(-1),
        )
        loss.backward()
        self.assertIsNotNone(model.embedding.weight.grad)
        runtime_config = config.runtime_json()
        self.assertEqual(runtime_config["model_type"], "numi_bolt")
        self.assertEqual(runtime_config["initialization"], "random")
        self.assertEqual(runtime_config["max_sequence_length"], 32)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tokenizer_path = root / "tokenizer.json"
            write_test_tokenizer(tokenizer_path)
            export_cpp_checkpoint(model, root / "export", tokenizer_path)
            weights = load_file(str(root / "export" / "model.safetensors"))
            self.assertEqual(tuple(weights["embedding.weight"].shape), (config.vocab_size, config.hidden_size))
            self.assertEqual(tuple(weights["layers.0.wq.weight"].shape), (config.hidden_size, config.hidden_size))
            self.assertEqual(tuple(weights["layers.0.wk.weight"].shape), (config.hidden_size, config.num_key_value_heads * config.head_dim))
            self.assertNotIn("lm_head.weight", weights)
            self.assertEqual(json.loads((root / "export" / "manifest.json").read_text())["pretrained_weights"], False)
            self.assertEqual(json.loads((root / "export" / "config.json").read_text())["model_type"], "numi_bolt")


    def test_random_checkpoint_can_generate_a_response(self):
        with tempfile.TemporaryDirectory() as temp:
            tokenizer_path = Path(temp) / "numi_tokenizer.json"
            write_test_tokenizer(tokenizer_path)
            tokenizer = NumiTokenizer(tokenizer_path)
            config = BoltConfig(
                vocab_size=len(tokenizer.vocab), hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=32,
            )
            model = NumiBOLT(config)
            response = generate_response(
                model, tokenizer, "Hola, ¿qué puedes hacer?", "chat",
                max_new_tokens=4, temperature=0.8, top_k=8, top_p=0.9,
                seed=9, device=torch.device("cpu"),
            )
            self.assertIsInstance(response, str)

    def test_sft_masks_prompt_and_trains_only_assistant_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "numi_tokenizer.json"
            write_test_tokenizer(path)
            tokenizer = NumiTokenizer(path)
            examples = encode_examples([
                {"messages": [
                    {"role": "system", "content": "Be accurate."},
                    {"role": "user", "content": "What is 2 + 2?"},
                    {"role": "assistant", "content": "4."},
                ]},
                {"prompt": "Write a greeting.", "response": "Hello."},
            ], tokenizer, seq_len=64)
            self.assertEqual(len(examples), 2)
            self.assertTrue(all(any(label != -100 for label in row["labels"]) for row in examples))
            self.assertTrue(any(label == -100 for label in examples[0]["labels"]))


if __name__ == "__main__":
    unittest.main()
