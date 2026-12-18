"""Quick sanity checks for the decoder-only transformer.

Run with:  py tests/smoke_test.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from blessformer import Transformer, TransformerConfig  # noqa: E402


def main() -> None:
    # 1. Tiny config: shapes and loss.
    cfg = TransformerConfig(
        vocab_size=64, max_seq_len=32, d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0
    )
    model = Transformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, cfg.vocab_size), logits.shape
    assert torch.isfinite(loss), loss

    # 2. The default config is the 8192-vocabulary target and still runs.
    cfg_8k = TransformerConfig(
        max_seq_len=64, d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0
    )
    assert cfg_8k.vocab_size == 8192
    model_8k = Transformer(cfg_8k)
    x_8k = torch.randint(0, 8192, (1, 8))
    out_8k = model_8k(x_8k)
    assert out_8k.shape == (1, 8, 8192), out_8k.shape

    # 3. Causality: changing a future token must not change earlier logits.
    model.eval()
    a = torch.randint(0, cfg.vocab_size, (1, 12))
    b = a.clone()
    b[0, -1] = (b[0, -1] + 1) % cfg.vocab_size
    with torch.no_grad():
        la, lb = model(a), model(b)
    assert torch.allclose(la[:, :-1], lb[:, :-1], atol=1e-6)
    assert not torch.allclose(la[:, -1], lb[:, -1])

    # 4. Generation respects the requested number of new tokens.
    gen = model.generate(a[:, :3], max_new_tokens=5)
    assert gen.shape == (1, 8), gen.shape

    # 5. Sequences longer than max_seq_len are rejected.
    too_long = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len + 1))
    try:
        model(too_long)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for sequence longer than max_seq_len")

    # 6. Parameter counting with tied vs. untied embeddings.
    cfg_untied = TransformerConfig(
        vocab_size=cfg.vocab_size, max_seq_len=cfg.max_seq_len, d_model=cfg.d_model,
        n_layers=cfg.n_layers, n_heads=cfg.n_heads, d_ff=cfg.d_ff,
        dropout=0.0, tie_embeddings=False,
    )
    tied, untied = Transformer(cfg), Transformer(cfg_untied)
    table_params = cfg.vocab_size * cfg.d_model + cfg.max_seq_len * cfg.d_model
    assert tied.num_parameters() == tied.num_parameters(non_embedding=True) + table_params
    assert untied.num_parameters() == untied.num_parameters(non_embedding=True) + table_params + cfg.vocab_size * cfg.d_model
    assert tied.num_parameters(non_embedding=True) == untied.num_parameters(non_embedding=True)

    # 7. KV cache: incremental decoding reproduces full-sequence logits.
    seq = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        full_logits = model(seq)
        cache = [None] * cfg.n_layers
        prefill = model(seq[:, :4], kv_cache=cache)
        assert torch.allclose(prefill, full_logits[:, :4], atol=1e-5)
        step_logits = []
        for t in range(4, 10):
            out = model(seq[:, t:t + 1], kv_cache=cache)
            step_logits.append(out[:, -1])
        step_logits = torch.stack(step_logits, dim=1)
        assert torch.allclose(step_logits, full_logits[:, 4:], atol=1e-5)

        # 8. Greedy generation with the cache matches an uncached greedy loop.
        prompt = torch.randint(0, cfg.vocab_size, (1, 3))
        cached = model.generate(prompt, max_new_tokens=5, temperature=0)
        uncached = prompt.clone()
        for _ in range(5):
            nxt = model(uncached)[:, -1, :].argmax(dim=-1, keepdim=True)
            uncached = torch.cat((uncached, nxt), dim=1)
        assert torch.equal(cached, uncached)

        # 9. Generation that would exceed max_seq_len is rejected.
        try:
            model.generate(torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len)), max_new_tokens=1)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError when generation exceeds max_seq_len")

    default_params = Transformer(TransformerConfig()).num_parameters()
    print("All checks passed.")
    print(f"Default config parameters: {default_params:,}")


if __name__ == "__main__":
    main()
