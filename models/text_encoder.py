import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class TextEncoder(nn.Module):

    def __init__(self, path: str) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.text_model = AutoModel.from_pretrained(path)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> 'TextEncoder':
        return super().train(False)

    @torch.no_grad()
    def forward(self, texts: list) -> tuple:
        inputs = self.tokenizer(list(texts), return_tensors='pt', padding=True)
        inputs = inputs.to(self.text_model.device)
        word = self.text_model(**inputs).last_hidden_state
        return word.float(), inputs.attention_mask.bool()

    @torch.no_grad()
    def null(self, n: int) -> tuple:
        return zero_rows(self([''] * n), np.zeros(n, bool))


def zero_rows(text: tuple, keep) -> tuple:
    word, mask = text
    keep = torch.as_tensor(np.asarray(keep), device=word.device)
    return word * keep[:, None, None].to(word.dtype), mask
