import json
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer


def _get_local_model_type(model: str) -> str | None:
    config_path = Path(model) / "config.json"
    if not config_path.is_file():
        return None
    with config_path.open(encoding="utf-8") as file:
        return json.load(file).get("model_type")


def load_tokenizer(model: str, model_type: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(
        model,
        use_fast=True,
        trust_remote_code=False,
    )
    if model_type is None:
        model_type = _get_local_model_type(model)

    # Transformers 5 may reconstruct this legacy DeepSeek tokenizer as a
    # SentencePiece tokenizer, even though tokenizer.json stores a BPE model.
    # Reusing the serialized backend preserves the checkpoint's token IDs and
    # byte-level decoder.
    tokenizer_path = Path(model) / "tokenizer.json"
    if model_type == "deepseek" and tokenizer_path.is_file():
        tokenizer._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer_config_path = Path(model) / "tokenizer_config.json"
        if tokenizer_config_path.is_file():
            with tokenizer_config_path.open(encoding="utf-8") as file:
                tokenizer_config = json.load(file)
            tokenizer.add_bos_token = tokenizer_config.get(
                "add_bos_token",
                False,
            )
            tokenizer.add_eos_token = tokenizer_config.get(
                "add_eos_token",
                False,
            )
    return tokenizer
