"""Small tokenizers adapter for the two pinned lightweight checkpoints.

The Rust tokenizer JSON performs the exact tokenization. Chat formatting is the
literal template shipped with SmolLM2; unrecognized templates fail explicitly.
No transformers or torch module is imported at inference time.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

SMOLLM_CHAT_TEMPLATE = "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"


def _content(value):
    return value.get("content") if isinstance(value, dict) else value


class TokenizerEncoding(dict):
    """The tiny subset of BatchEncoding used by existing callers."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


class TokenizerAdapter:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.backend = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.config = json.loads((self.model_dir / "tokenizer_config.json").read_text())
        self.lock = threading.RLock()
        self.backend.no_padding()
        self.backend.no_truncation()
        self.model_max_length = int(self.config.get("model_max_length", 8192))
        self.vocab_size = self.backend.get_vocab_size(with_added_tokens=False)
        special = self.config.get("added_tokens_decoder", {})
        self.all_special_ids = [int(key) for key, value in special.items() if value.get("special")]
        for name in ("bos", "eos", "pad", "unk", "cls", "sep", "mask"):
            token = _content(self.config.get(f"{name}_token"))
            token_id = self.backend.token_to_id(token) if token is not None else None
            setattr(self, f"{name}_token", token)
            setattr(self, f"{name}_token_id", token_id)
            if token_id is not None and token_id not in self.all_special_ids:
                self.all_special_ids.append(token_id)
        self.all_special_tokens = self.convert_ids_to_tokens(self.all_special_ids)

    def __len__(self):
        return self.backend.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str, add_special_tokens: bool = True, *,
               truncation: bool = False, max_length: int | None = None) -> list[int]:
        with self.lock:
            if truncation:
                self.backend.enable_truncation(
                    max_length=max_length or self.model_max_length,
                    direction=self.config.get("truncation_side", "right"),
                )
            else:
                self.backend.no_truncation()
            try:
                return self.backend.encode(text, add_special_tokens=add_special_tokens).ids
            finally:
                self.backend.no_truncation()

    def __call__(self, text: str, *, truncation: bool = False, max_length: int | None = None,
                 add_special_tokens: bool = True, return_tensors=None, verbose=None, **kwargs):
        if kwargs:
            raise TypeError(f"unsupported tokenizer options: {', '.join(kwargs)}")
        ids = self.encode(text, add_special_tokens, truncation=truncation, max_length=max_length)
        result = TokenizerEncoding(input_ids=ids, attention_mask=[1] * len(ids))
        if return_tensors is None:
            return result
        if return_tensors == "np":
            return TokenizerEncoding({key: np.asarray([value], dtype=np.int64) for key, value in result.items()})
        raise ValueError("the lightweight tokenizer supports return_tensors='np' only")

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, (int, np.integer)):
            return self.backend.id_to_token(int(ids))
        return [self.backend.id_to_token(int(value)) for value in ids]

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            value = self.backend.token_to_id(tokens)
            return self.unk_token_id if value is None else value
        return [self.convert_tokens_to_ids(token) for token in tokens]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return self.backend.decoder.decode(tokens)

    def decode(self, ids, skip_special_tokens: bool = False,
               clean_up_tokenization_spaces: bool | None = None) -> str:
        if isinstance(ids, (int, np.integer)):
            ids = [int(ids)]
        result = self.backend.decode([int(value) for value in ids], skip_special_tokens=skip_special_tokens)
        clean = self.config.get("clean_up_tokenization_spaces", False) if clean_up_tokenization_spaces is None else clean_up_tokenization_spaces
        if clean:
            for old, new in ((" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","),
                             (" ' ", "'"), (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"),
                             (" 've", "'ve"), (" 're", "'re")):
                result = result.replace(old, new)
        return result

    def apply_chat_template(self, messages: list[dict], *, tokenize: bool = True,
                            add_generation_prompt: bool = False, return_tensors=None):
        if self.config.get("chat_template") != SMOLLM_CHAT_TEMPLATE:
            raise ValueError("unsupported chat template; verify the model's pinned template")
        chunks = []
        if messages and messages[0]["role"] != "system":
            chunks.append("<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n")
        for message in messages:
            chunks.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n")
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
        text = "".join(chunks)
        if not tokenize:
            return text
        ids = self.encode(text, add_special_tokens=False)
        if return_tensors is None:
            return ids
        if return_tensors == "np":
            return np.asarray([ids], dtype=np.int64)
        raise ValueError("the lightweight tokenizer supports return_tensors='np' only")


LiteTokenizer = TokenizerAdapter
