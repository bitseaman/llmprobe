from __future__ import annotations

# Design requirements (moved from PROJECT_DESIGN.md):
# - Concept matching must be reusable and data-driven.
# - Ranking/aggregation logic must stay independent of model internals.
# - Tests use a fake bundle to avoid real model loading.

from types import SimpleNamespace

import numpy as np
import torch

from src.probes import concept_match
from src.probes.concept_match import ConceptMatcher


def test_l2_normalize_unit_length_and_zero_safe():
    vec = np.array([3.0, 4.0])
    out = concept_match.l2_normalize(vec)
    assert np.isclose(np.linalg.norm(out), 1.0)
    zero = np.zeros(3)
    np.testing.assert_array_equal(concept_match.l2_normalize(zero), zero)


def test_build_value_to_type_flattens_catalog():
    mapping = ConceptMatcher._build_value_to_type({"fruit": ["apple", "pear"], "color": ["red"]})
    assert mapping == {"apple": "fruit", "pear": "fruit", "red": "color"}


def _matcher_with_vectors():
    m = ConceptMatcher.__new__(ConceptMatcher)
    m.value_vectors = {
        "apple": concept_match.l2_normalize(np.array([1.0, 0.0, 0.0])),
        "pear": concept_match.l2_normalize(np.array([0.9, 0.1, 0.0])),
        "red": concept_match.l2_normalize(np.array([0.0, 1.0, 0.0])),
    }
    m.type_vectors = {
        "fruit": concept_match.l2_normalize(np.array([0.95, 0.05, 0.0])),
        "color": concept_match.l2_normalize(np.array([0.0, 1.0, 0.0])),
    }
    m.type_prototype_vectors = m.type_vectors
    m.value_to_type = {"apple": "fruit", "pear": "fruit", "red": "color"}
    return m


def test_top_matches_orders_by_score():
    m = _matcher_with_vectors()
    query = concept_match.l2_normalize(np.array([1.0, 0.0, 0.0]))
    rows = m._top_matches(query, m.value_vectors, top_k=2)
    assert [r["term"] for r in rows] == ["apple", "pear"]
    assert rows[0]["score"] >= rows[1]["score"]


def test_annotate_values_attaches_parent_type():
    m = _matcher_with_vectors()
    annotated = m._annotate_values([{"term": "apple", "score": 0.9}, {"term": "unknown", "score": 0.1}])
    assert annotated[0]["parent_type"] == "fruit"
    assert annotated[1]["parent_type"] == "unmapped"


def test_aggregate_type_scores_sums_and_counts():
    m = _matcher_with_vectors()
    agg = m._aggregate_type_scores(
        [{"term": "apple", "score": 0.8}, {"term": "pear", "score": 0.6}, {"term": "red", "score": 0.5}],
        top_k=5,
    )
    fruit = next(r for r in agg if r["term"] == "fruit")
    assert fruit["match_count"] == 2
    assert np.isclose(fruit["score"], 1.4)
    # sorted descending
    assert agg[0]["score"] >= agg[-1]["score"]


def test_match_returns_types_values_and_catalog_types():
    m = _matcher_with_vectors()
    result = m.match(np.array([1.0, 0.0, 0.0]), top_k=2)
    assert set(result) == {"types", "values", "catalog_types"}
    assert result["values"][0]["term"] == "apple"
    assert all("parent_type" in row for row in result["values"])


def test_explain_dimension_axis_direction_and_types():
    m = _matcher_with_vectors()
    concepts, types = m.explain_dimension_axis(0, direction="positive", scale=1.0, top_k=2)
    assert concepts[0]["term"] == "apple"  # largest coord on dim 0
    assert concepts[0]["alignment"] >= concepts[1]["alignment"]
    assert types and "score" in types[0]
    neg_concepts, _ = m.explain_dimension_axis(0, direction="negative", scale=1.0, top_k=1)
    assert neg_concepts[0]["term"] == "red"  # smallest coord flips to top when negated


def test_explain_top_dims_wraps_dimension_axis():
    m = _matcher_with_vectors()
    out = m.explain_top_dims(np.zeros(3), [{"dim": 0, "value": 2.0}, {"dim": 1, "value": -1.0}], top_k=2)
    assert [o["dim"] for o in out] == [0, 1]
    assert out[0]["direction"] == "positive"
    assert out[1]["direction"] == "negative"
    assert "aligned_concepts" in out[0] and "aligned_types" in out[0]


# --- full __init__ path with a fake bundle ---------------------------------


class _FakeTokenizer:
    def __call__(self, text, return_tensors="pt"):
        ids = [sum(ord(c) for c in text) % 7]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


class _FakeModel(torch.nn.Module):
    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self._p = torch.nn.Parameter(torch.zeros(1))

    def __call__(self, input_ids=None, output_hidden_states=False, **kwargs):
        tid = int(input_ids[0, -1])
        vec = torch.zeros(self.dim)
        vec[tid % self.dim] = 1.0 + tid * 0.01
        hidden = vec.reshape(1, 1, self.dim)
        return SimpleNamespace(hidden_states=(hidden,))


def test_full_init_embeds_terms_and_builds_prototypes(tmp_path):
    types_file = tmp_path / "types.txt"
    values_file = tmp_path / "values.txt"
    catalog = tmp_path / "catalog.yaml"
    types_file.write_text("fruit\ncolor\n", encoding="utf-8")
    values_file.write_text("apple\npear\nred\n", encoding="utf-8")
    catalog.write_text("types:\n  fruit: [apple, pear]\n  color: [red]\n", encoding="utf-8")

    bundle = SimpleNamespace(tokenizer=_FakeTokenizer(), model=_FakeModel(dim=4))
    matcher = ConceptMatcher(bundle, types_file, values_file, catalog_path=catalog)

    assert set(matcher.value_vectors) == {"apple", "pear", "red"}
    assert set(matcher.type_prototype_vectors) == {"fruit", "color"}
    # embedded vectors are l2-normalized
    for vec in matcher.value_vectors.values():
        assert np.isclose(np.linalg.norm(vec), 1.0)
    result = matcher.match(matcher.value_vectors["apple"], top_k=3)
    assert result["values"][0]["term"] == "apple"
