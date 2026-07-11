from __future__ import annotations

# Design requirements (moved from PROJECT_DESIGN.md):
# - Vector ranking helpers must stay model-agnostic and shape-safe.
# - Tests use a tiny in-memory linear model to avoid real model loading.

import pytest
import torch
import torch.nn as nn

from src.utils import logits


class _TinyLMHead(nn.Module):
    def __init__(self, hidden_dim: int, vocab_size: int) -> None:
        super().__init__()
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self._input_embeddings = nn.Embedding(vocab_size, hidden_dim)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.arange(vocab_size * hidden_dim, dtype=torch.float32).reshape(vocab_size, hidden_dim) / 10.0)
            self._input_embeddings.weight.copy_(self.lm_head.weight.clone())

    def get_input_embeddings(self):
        return self._input_embeddings


class _NoHeadModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._p = nn.Parameter(torch.zeros(1))

    def get_input_embeddings(self):
        return None


class _StubTokenizer:
    def convert_ids_to_tokens(self, ids):
        return [f"tok{i}" for i in ids]

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return f"<{ids[0]}>"


def test_rank_vector_by_logits_orders_by_logit_and_uses_tokenizer():
    model = _TinyLMHead(hidden_dim=4, vocab_size=6)
    vector = [1.0, 1.0, 1.0, 1.0]
    rows = logits.rank_vector_by_logits(
        model=model,
        vector=vector,
        tokenizer=_StubTokenizer(),
        top_k=3,
        apply_final_norm=False,
    )
    assert len(rows) == 3
    # Higher token ids have larger weights, so logits are monotonic in token id.
    assert rows[0]["token_id"] == 5
    assert [r["rank"] for r in rows] == [1, 2, 3]
    logit_values = [r["logit"] for r in rows]
    assert logit_values == sorted(logit_values, reverse=True)
    assert rows[0]["token"] == "tok5"
    assert rows[0]["text"] == "<5>"


def test_rank_vector_by_logits_without_tokenizer_returns_blank_text():
    model = _TinyLMHead(hidden_dim=3, vocab_size=4)
    rows = logits.rank_vector_by_logits(model=model, vector=[0.1, 0.2, 0.3], top_k=2)
    assert len(rows) == 2
    assert all(r["token"] == "" and r["text"] == "" for r in rows)


def test_rank_vector_by_logits_returns_empty_without_lm_head():
    rows = logits.rank_vector_by_logits(model=_NoHeadModel(), vector=[0.0])
    assert rows == []


def test_rank_vector_by_logits_top_k_clamped_to_vocab():
    model = _TinyLMHead(hidden_dim=2, vocab_size=3)
    rows = logits.rank_vector_by_logits(model=model, vector=[1.0, 1.0], top_k=99)
    assert len(rows) == 3


def test_rank_vector_by_cosine_prefers_aligned_embedding():
    model = _TinyLMHead(hidden_dim=4, vocab_size=6)
    target = model.get_input_embeddings().weight[5].detach().tolist()
    rows = logits.rank_vector_by_cosine(model=model, vector=target, top_k=2)
    assert rows[0]["token_id"] == 5
    assert rows[0]["cosine_similarity"] == pytest.approx(1.0, abs=1e-4)


def test_rank_vector_by_cosine_returns_empty_without_embeddings():
    rows = logits.rank_vector_by_cosine(model=_NoHeadModel(), vector=[0.0])
    assert rows == []


def test_rank_vector_by_cosine_rejects_matrix_shape_mismatch():
    model = _TinyLMHead(hidden_dim=4, vocab_size=6)
    with pytest.raises(ValueError, match="shape mismatch"):
        logits.rank_vector_by_cosine(
            model=model,
            vector=[1.0, 1.0, 1.0, 1.0],
            compare_matrix=torch.zeros(3, 5),
        )


def test_rank_vector_logits_and_cosine_attaches_cosine():
    model = _TinyLMHead(hidden_dim=4, vocab_size=6)
    rows = logits.rank_vector_logits_and_cosine(
        model=model,
        vector=[1.0, 1.0, 1.0, 1.0],
        top_k=3,
        apply_final_norm=False,
    )
    assert len(rows) == 3
    assert all("cosine_similarity" in r and "logit" in r for r in rows)


def test_rank_vector_logits_and_cosine_can_skip_cosine():
    model = _TinyLMHead(hidden_dim=4, vocab_size=6)
    rows = logits.rank_vector_logits_and_cosine(
        model=model,
        vector=[1.0, 1.0, 1.0, 1.0],
        top_k=2,
        include_cosine=False,
    )
    assert all("cosine_similarity" not in r for r in rows)


def test_rank_vector_logits_and_cosine_empty_when_no_lm_head():
    assert logits.rank_vector_logits_and_cosine(model=_NoHeadModel(), vector=[0.0]) == []
