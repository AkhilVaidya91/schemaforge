"""Output layer evaluated only on the allowed rows when few tokens are allowed."""
from __future__ import annotations

import torch


class OutputHead:
    def __init__(self, weight: torch.Tensor):
        self.W = weight.detach()  # [vocab, hidden] (tied with the embeddings)
        self.vocab_size = self.W.shape[0]

    def dense(self, h: torch.Tensor) -> torch.Tensor:
        """Scores for all tokens: h [hidden] -> [vocab]."""
        return torch.mv(self.W, h.to(self.W.dtype)).float()

    def sparse(self, h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Scores for `ids` only: W[ids] @ h."""
        return torch.mv(self.W.index_select(0, ids), h.to(self.W.dtype)).float()
