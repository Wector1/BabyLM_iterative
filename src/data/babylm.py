import os
import re
from pathlib import Path
from random import randrange, sample

import torch
from torch.utils.data import Subset

from src.data.dataset import BaseDataset
from src.logger import custom_logger


class BabylmDataset(BaseDataset):
    def __init__(
        self,
        tokenizer,
        path,
        evaluate: bool = False,
        random_chunk: bool = False,
        seq_length: int = 512,
        subsample_size: int | None = None,
        always_load_from_file: bool = False,
        glob: str = "*.txt",
        name_like: str = "",
    ):
        self.seq_length = seq_length
        self.offset = 0
        self.tokenizer = tokenizer
        self.random_chunk = random_chunk

        self.start_id = tokenizer.cls_token_id
        self.end_id = tokenizer.sep_token_id
        self.raw_seq_length = seq_length - 2

        tokenizer_name = tokenizer.__class__.__name__
        tokenizer_dir = os.path.join(path, "tokenized")
        Path(tokenizer_dir).mkdir(parents=True, exist_ok=True)
        tokenized_file = Path(
            os.path.join(
                tokenizer_dir,
                f"babylm_{tokenizer_name}_{tokenizer.vocab_size}.pt",
            )
        )

        src_files = sorted(
            [str(p) for p in Path(path).expanduser().glob(glob) if re.search(name_like, p.name)]
        )

        if tokenized_file.exists() and not always_load_from_file:
            custom_logger.info(f"Loading data from {tokenized_file}")
            self.data = torch.load(tokenized_file)
        else:
            data = []

            for src_file in src_files:
                text = Path(src_file).read_text(encoding="utf-8")
                encoded = self.tokenizer.encode(text, add_special_tokens=False)
                data.extend(encoded)

            self.data = torch.tensor(data)

            torch.save(self.data, tokenized_file)

        if subsample_size is not None:
            eval_indices = sample(range(len(self.data)), subsample_size)
            self.data = Subset(self.data, eval_indices)

    def __len__(self):
        if self.random_chunk:
            return len(self.data) // self.raw_seq_length - 1
        return (len(self.data) - self.offset) // self.raw_seq_length

    def __getitem__(self, i):
        if self.random_chunk:
            offset = randrange(self.raw_seq_length)
            start = i * self.raw_seq_length + offset
            end = start + self.raw_seq_length
        else:
            start = i * self.raw_seq_length + self.offset
            end = start + self.raw_seq_length

        raw_tokens = self.data[start:end]

        parts = []
        if self.start_id is not None:
            parts.append(torch.tensor([self.start_id], dtype=torch.long))
        parts.append(raw_tokens)
        if self.end_id is not None:
            parts.append(torch.tensor([self.end_id], dtype=torch.long))

        return torch.cat(parts)
