import os

from omegaconf import DictConfig
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def get_tokenizer(config: DictConfig):
    tokenizer_name = config["tokenizer"]["name"]
    tokenizer_path = os.path.join("tokenizer", "tokenizers_trained", tokenizer_name)

    if os.path.isdir(tokenizer_path):
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    seq_length = config["tokenizer"].get("max_position_embeddings", None)
    if seq_length is not None:
        tokenizer.model_max_length = seq_length

    add_mask_token = config["tokenizer"].get("add_mask_token", False)
    if add_mask_token and tokenizer.mask_token is None:
        tokenizer.add_special_tokens({"mask_token": "[MASK]"})

    return tokenizer
