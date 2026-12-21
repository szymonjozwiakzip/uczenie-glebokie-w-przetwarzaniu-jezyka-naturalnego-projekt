from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer


def _config_source(model_name_or_path: str) -> Path:
    path = Path(model_name_or_path)
    if path.is_dir() and (path / "config.json").exists():
        return path / "config.json"
    return Path(hf_hub_download(model_name_or_path, "config.json"))


def load_plt5_config(model_name_or_path: str) -> T5Config:
    raw = json.loads(_config_source(model_name_or_path).read_text(encoding="utf-8"))
    if "initializer_factor" in raw:
        raw["initializer_factor"] = float(raw["initializer_factor"])
    if "layer_norm_epsilon" in raw:
        raw["layer_norm_epsilon"] = float(raw["layer_norm_epsilon"])
    return T5Config.from_dict(raw)


def load_tokenizer(model_name_or_path: str) -> T5Tokenizer:
    return T5Tokenizer.from_pretrained(model_name_or_path)


def load_seq2seq(model_name_or_path: str) -> tuple[T5Tokenizer, T5ForConditionalGeneration]:
    tokenizer = load_tokenizer(model_name_or_path)
    config = load_plt5_config(model_name_or_path)
    model = T5ForConditionalGeneration.from_pretrained(model_name_or_path, config=config)
    return tokenizer, model
