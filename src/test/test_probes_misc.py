from __future__ import annotations

# Design requirements (moved from PROJECT_DESIGN.md):
# - BaseProbe defines an abstract fit/evaluate contract.
# - Symbolic attribute registry must degrade gracefully for unknown tokens.

import pytest

from src.probes.probe_base import BaseProbe
from src.probes.symbolic_attributes import SymbolicAttributeRegistry


def test_base_probe_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        BaseProbe()


def test_base_probe_subclass_must_implement_contract():
    class _Partial(BaseProbe):
        def fit(self, features, labels):
            return self

    with pytest.raises(TypeError):
        _Partial()


def test_base_probe_concrete_subclass_works():
    class _Probe(BaseProbe):
        def fit(self, features, labels):
            self.trained = True
            return self

        def evaluate(self, features, labels):
            return {"accuracy": 1.0}

    probe = _Probe().fit([[1]], [0])
    assert probe.trained is True
    assert probe.evaluate([[1]], [0]) == {"accuracy": 1.0}


def _write_registry(tmp_path):
    path = tmp_path / "symbolic.yaml"
    path.write_text(
        "tokens:\n"
        "  '+':\n"
        "    token_class: math_operator\n"
        "    operation: addition\n"
        "    arity: ''\n",
        encoding="utf-8",
    )
    return path


def test_symbolic_registry_known_token_profile(tmp_path):
    reg = SymbolicAttributeRegistry(_write_registry(tmp_path))
    assert reg.has_token("+") is True
    profile = reg.get_token_profile("+")
    assert profile["token_class"] == "math_operator"
    assert profile["attribute_probe_enabled"] is True
    assert profile["attribute_mode"] == "symbolic"


def test_symbolic_registry_unknown_token_profile(tmp_path):
    reg = SymbolicAttributeRegistry(_write_registry(tmp_path))
    assert reg.has_token("zzz") is False
    profile = reg.get_token_profile("zzz")
    assert profile["attribute_probe_enabled"] is False
    assert profile["attribute_mode"] == "disabled"
    assert profile["match_domain"] == "none"


def test_symbolic_registry_build_predictions_skips_class_and_empty(tmp_path):
    reg = SymbolicAttributeRegistry(_write_registry(tmp_path))
    preds = reg.build_predictions("+")
    # token_class and empty-value keys are excluded.
    assert "token_class" not in preds
    assert "arity" not in preds
    assert preds["operation"]["top_prediction"] == {"label": "addition", "score": 1.0}
    assert preds["operation"]["source"] == "symbolic_registry"


def test_symbolic_registry_build_predictions_empty_for_unknown(tmp_path):
    reg = SymbolicAttributeRegistry(_write_registry(tmp_path))
    assert reg.build_predictions("zzz") == {}
