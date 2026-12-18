"""Model configuration for the BlessFormer decoder-only transformer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TransformerConfig:
    """Hyperparameters for the decoder-only transformer.

    The defaults describe a small, GPT-style model that is cheap to train and
    general on purpose. The number that is driven by the target use case is
    ``vocab_size``: the final tokenizer is expected to have ~8192 tokens, so
    that is the default here. Everything else can be scaled up later without
    touching the model code.
    """

    vocab_size: int = 8192        # ~8192 possible tokens for the final tokenizer
    max_seq_len: int = 1024       # context window (a full chess game fits comfortably)
    d_model: int = 512           # embedding / residual stream width
    n_layers: int = 8            # number of transformer blocks
    n_heads: int = 8             # attention heads (d_model must be divisible by n_heads)
    d_ff: int = 2048             # feed-forward hidden width
    dropout: float = 0.1
    bias: bool = False           # bias terms in linear layers (LayerNorm always has bias)
    tie_embeddings: bool = True  # share token embedding and output head weights

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @classmethod
    def small(cls, vocab_size: int = 8192, max_seq_len: int = 512) -> "TransformerConfig":
        """Small-tier config for the small dataset (~1.9M params at 8192 vocab)."""
        return cls(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_model=128,
            n_layers=4,
            n_heads=4,
            d_ff=512,
            dropout=0.1,
            tie_embeddings=True,
        )
