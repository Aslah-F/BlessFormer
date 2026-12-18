"""A basic decoder-only (GPT-style) transformer.

Everything is sized from :class:`TransformerConfig`, so the same code runs as a
tiny test model or as a larger model with an 8192-token vocabulary.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import functional as F

from .config import TransformerConfig


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with an explicit causal mask."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads

        # One projection for queries, keys and values, one for the output.
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: position i may only attend to positions <= i.
        # Not persistent so it stays out of state_dict; moves with the module.
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, config.max_seq_len, config.max_seq_len), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Apply attention. If ``kv_cache`` is given, it is a ``(k, v)`` pair of
        previously cached projections (or ``(None, None)`` on the first call);
        the updated ``(k, v)`` pair is returned alongside the output."""
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)

        # (B, T, C) -> (B, n_heads, T, d_head)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            if past_k is not None:
                k = torch.cat((past_k, k), dim=2)
                v = torch.cat((past_v, v), dim=2)

        # The new tokens sit at absolute positions past_len .. past_len + T - 1;
        # keys/values cover positions 0 .. past_len + T - 1.
        past_len = k.size(2) - T
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(
            ~self.mask[:, :, past_len:past_len + T, :past_len + T], float("-inf")
        )
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.proj(y))
        return y, ((k, v) if kv_cache is not None else None)


class MLP(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.fc_1 = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.fc_2 = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc_2(F.gelu(self.fc_1(x))))


class Block(nn.Module):
    """Pre-norm transformer block: attention then MLP, both with residuals."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, kv_cache = self.attn(self.ln_1(x), kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, kv_cache


class Transformer(nn.Module):
    """Decoder-only transformer language model.

    Forward returns logits of shape ``(batch, seq, vocab_size)``. If
    ``targets`` are given, a cross-entropy loss is returned as well; targets
    equal to -100 are ignored.

    Passing ``kv_cache`` (a list with one ``None`` per layer) enables
    incremental decoding: each layer's keys and values are stored in the list
    and the next call may pass just the newest token(s). This changes only
    speed, not the logits.
    """

    def __init__(self, config: Optional[TransformerConfig] = None) -> None:
        super().__init__()
        self.cfg = config or TransformerConfig()
        cfg = self.cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)
        # GPT-2 style scaled init for the residual output projections.
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and name.endswith(("proj", "fc_2")):
                nn.init.normal_(module.weight, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, module: nn.Module) -> None:
        # With tied embeddings the token embedding and LM head share one tensor;
        # initialize it once (via token_emb) instead of twice.
        if self.cfg.tie_embeddings and module is self.lm_head:
            return
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T = input_ids.shape

        past_len = 0
        if kv_cache is not None:
            if len(kv_cache) != len(self.blocks):
                raise ValueError(
                    f"kv_cache must have {len(self.blocks)} entries (one per layer), "
                    f"got {len(kv_cache)}"
                )
            if kv_cache[0] is not None:
                past_len = kv_cache[0][0].size(2)

        if past_len + T > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {past_len + T} exceeds max_seq_len {self.cfg.max_seq_len}"
            )

        positions = torch.arange(past_len, past_len + T, device=input_ids.device)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        x = self.emb_dropout(x)

        for i, block in enumerate(self.blocks):
            if kv_cache is None:
                x, _ = block(x)
            else:
                # None in the list means "caching enabled, nothing stored yet".
                entry = kv_cache[i] if kv_cache[i] is not None else (None, None)
                x, kv_cache[i] = block(x, entry)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
        )
        return logits, loss

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Count parameters, optionally excluding the embedding tables."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.token_emb.weight.numel()
            n -= self.pos_emb.weight.numel()
            if not self.cfg.tie_embeddings:
                n -= self.lm_head.weight.numel()
        return n

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample new tokens autoregressively using a KV cache.

        ``temperature=0`` is greedy. Prompt + generated tokens must fit within
        ``max_seq_len``; longer prompts are truncated from the left.
        """
        if input_ids.size(1) == 0:
            raise ValueError("input_ids must contain at least one token")
        was_training = self.training
        self.eval()
        try:
            idx = input_ids[:, -self.cfg.max_seq_len:]
            if idx.size(1) + max_new_tokens > self.cfg.max_seq_len:
                raise ValueError(
                    f"generation needs {idx.size(1) + max_new_tokens} positions, "
                    f"exceeding max_seq_len {self.cfg.max_seq_len}"
                )

            cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(self.blocks)
            logits = self(idx, kv_cache=cache)[:, -1, :]  # prefill the cache

            for step in range(max_new_tokens):
                if temperature == 0:
                    next_token = logits.argmax(dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k is not None:
                        k = min(top_k, logits.size(-1))
                        kth_value = torch.topk(logits, k).values[:, -1:]
                        logits = logits.masked_fill(logits < kth_value, float("-inf"))
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                idx = torch.cat((idx, next_token), dim=1)
                if step + 1 < max_new_tokens:
                    # Only the newest token needs to go through the model;
                    # previous keys/values are reused from the cache.
                    logits = self(next_token, kv_cache=cache)[:, -1, :]
        finally:
            self.train(was_training)
        return idx
