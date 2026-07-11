from __future__ import annotations

# Design requirements (moved from PROJECT_DESIGN.md):
# - Hidden-store protocol helpers must be deterministic and validated.
# - Store file layout must be preallocated, resumable, and read-through.
# - Tests use fake tokenizer/model to avoid real model loading.

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.utils import token_hidden_store as ths
from src.utils.token_hidden_store import HiddenStoreConfig, TokenHiddenStore


class _FakeTokenizer:
    def __init__(self, vocab_size: int = 8, bos_token_id: int | None = 1) -> None:
        self._vocab = {f"t{i}": i for i in range(vocab_size)}
        self.bos_token_id = bos_token_id

    def get_vocab(self):
        return self._vocab

    def __call__(self, text, add_special_tokens=False):
        # Map each character to a token id deterministically.
        ids = [(ord(ch) % 5) for ch in str(text)] or [0]
        return {"input_ids": ids}


class _FakeModel(torch.nn.Module):
    def __init__(self, n_layers: int, hidden_dim: int) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self._p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids=None, output_hidden_states=False, **kwargs):
        seq_len = int(input_ids.shape[1])
        hidden_states = tuple(
            torch.full((1, seq_len, self.hidden_dim), float(layer)) for layer in range(self.n_layers)
        )
        return SimpleNamespace(hidden_states=hidden_states)


def _make_config(tmp_path, protocol="bos0_assistant0", n_layers=3, hidden_dim=4):
    return HiddenStoreConfig(
        protocol=protocol,
        data_file=tmp_path / "hidden.bin",
        progress_file=tmp_path / "done.bin",
        n_layers=n_layers,
        hidden_dim=hidden_dim,
        dtype="float16",
        preallocate=True,
    )


# --- pure helpers -----------------------------------------------------------


@pytest.mark.parametrize(
    "bos,assistant,expected",
    [
        (False, False, "bos0_assistant0"),
        (True, False, "bos1_assistant0"),
        (True, True, "bos1_assistant1"),
    ],
)
def test_protocol_from_flags_valid(bos, assistant, expected):
    assert ths.protocol_from_flags(bos=bos, assistant=assistant) == expected


def test_protocol_from_flags_rejects_assistant_without_bos():
    with pytest.raises(ValueError, match="requires bos"):
        ths.protocol_from_flags(bos=False, assistant=True)


def test_storage_protocol_name_versioning():
    assert ths._storage_protocol_name("bos1_assistant0") == "bos1_assistant0_userhdr"
    assert ths._storage_protocol_name("bos1_assistant1") == "bos1_assistant1_chatgen"
    assert ths._storage_protocol_name("bos0_assistant0") == "bos0_assistant0"


def test_parse_token_ids_with_bos_alias_resolves_bos():
    tok = _FakeTokenizer(bos_token_id=1)
    assert ths.parse_token_ids_with_bos_alias(tok, "<BOS>") == [1]
    assert ths.parse_token_ids_with_bos_alias(tok, "  bos ") == [(ord(ch) % 5) for ch in "bos"]


def test_parse_token_ids_with_bos_alias_missing_bos_raises():
    tok = _FakeTokenizer(bos_token_id=None)
    with pytest.raises(ValueError, match="bos_token_id"):
        ths.parse_token_ids_with_bos_alias(tok, "<bos>")


def test_normalize_chat_template_ids_variants():
    assert ths._normalize_chat_template_ids({"input_ids": [1, 2, 3]}) == [1, 2, 3]
    assert ths._normalize_chat_template_ids([[4, 5]]) == [4, 5]
    assert ths._normalize_chat_template_ids((6, 7)) == [6, 7]
    assert ths._normalize_chat_template_ids(None) == []
    assert ths._normalize_chat_template_ids(123) == []


def test_build_protocol_input_ids_passthrough_and_errors():
    tok = _FakeTokenizer()
    assert ths.build_protocol_input_ids(tok, "bos0_assistant0", [3, 4]) == [3, 4]
    with pytest.raises(ValueError, match="empty"):
        ths.build_protocol_input_ids(tok, "bos0_assistant0", [])
    with pytest.raises(ValueError, match="Unsupported"):
        ths.build_protocol_input_ids(tok, "nonsense", [1])


# --- build_hidden_store_config ---------------------------------------------


def test_build_hidden_store_config_explicit_dims(tmp_path):
    cfg = ths.build_hidden_store_config(
        {
            "hidden_store": {
                "protocol": "bos0_assistant0",
                "n_layers": 5,
                "hidden_dim": 16,
                "data_file": str(tmp_path / "d.{protocol}.bin"),
                "progress_file": str(tmp_path / "p.{protocol}.bin"),
            }
        }
    )
    assert cfg.n_layers == 5 and cfg.hidden_dim == 16
    assert cfg.protocol == "bos0_assistant0"
    assert cfg.data_file.name == "d.bos0_assistant0.bin"


def test_build_hidden_store_config_infers_dims_from_bundle(tmp_path):
    bundle = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=7, hidden_size=32)))
    cfg = ths.build_hidden_store_config(
        {"hidden_store": {"protocol": "bos0_assistant0", "data_file": str(tmp_path / "d.{protocol}.bin"), "progress_file": str(tmp_path / "p.{protocol}.bin")}},
        bundle=bundle,
    )
    # inferred layers = num_hidden_layers + 1
    assert cfg.n_layers == 8 and cfg.hidden_dim == 32


def test_build_hidden_store_config_rejects_unknown_protocol():
    with pytest.raises(ValueError, match="Unsupported"):
        ths.build_hidden_store_config({"hidden_store": {"protocol": "weird"}})


def test_build_hidden_store_config_requires_dimensions():
    with pytest.raises(ValueError, match="dimension inference failed"):
        ths.build_hidden_store_config({"hidden_store": {"protocol": "bos0_assistant0"}})


# --- TokenHiddenStore -------------------------------------------------------


def test_store_rejects_non_float16(tmp_path):
    cfg = _make_config(tmp_path)
    bad = HiddenStoreConfig(**{**cfg.__dict__, "dtype": "float32"})
    with pytest.raises(ValueError, match="float16"):
        TokenHiddenStore(bad, _FakeTokenizer())


def test_store_preallocates_files_and_infers_token_count(tmp_path):
    store = TokenHiddenStore(_make_config(tmp_path), _FakeTokenizer(vocab_size=8))
    assert store.token_count == 8  # max token id (7) + 1
    assert cfg_size(store) == store.cfg.data_file.stat().st_size
    assert store.cfg.progress_file.stat().st_size == store.token_count


def cfg_size(store):
    return store.record_size * store.token_count


def test_store_contains_and_write_roundtrip(tmp_path):
    store = TokenHiddenStore(_make_config(tmp_path, n_layers=3, hidden_dim=4), _FakeTokenizer())
    assert store.contains(2) is False
    assert store.get_layer_vector(2, 0) is None
    layers = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
    store._write_layers(2, layers)
    assert store.contains(2) is True
    np.testing.assert_allclose(store.get_layer_vector(2, 1), layers[1], rtol=1e-3)
    np.testing.assert_allclose(store.get_all_layers(2), layers, rtol=1e-3)
    store.flush()  # no error


def test_store_write_layers_rejects_bad_shape(tmp_path):
    store = TokenHiddenStore(_make_config(tmp_path, n_layers=3, hidden_dim=4), _FakeTokenizer())
    with pytest.raises(ValueError, match="Invalid layer shape"):
        store._write_layers(1, np.zeros((2, 4), dtype=np.float32))


def test_store_validates_token_and_layer_bounds(tmp_path):
    store = TokenHiddenStore(_make_config(tmp_path, n_layers=3, hidden_dim=4), _FakeTokenizer(vocab_size=8))
    with pytest.raises(IndexError, match="token_id out of range"):
        store.contains(999)
    with pytest.raises(IndexError, match="layer_idx out of range"):
        store.get_layer_vector(0, 99)


def test_store_size_mismatch_raises_on_reopen(tmp_path):
    cfg = _make_config(tmp_path, n_layers=3, hidden_dim=4)
    TokenHiddenStore(cfg, _FakeTokenizer(vocab_size=8))
    # Corrupt the data file size, then reopening must complain.
    with cfg.data_file.open("r+b") as fh:
        fh.truncate(10)
    with pytest.raises(ValueError, match="data file size mismatch"):
        TokenHiddenStore(cfg, _FakeTokenizer(vocab_size=8))


def test_store_get_or_compute_layers_writes_through(tmp_path):
    store = TokenHiddenStore(_make_config(tmp_path, n_layers=3, hidden_dim=4), _FakeTokenizer())
    bundle = SimpleNamespace(model=_FakeModel(n_layers=3, hidden_dim=4))
    result = store.get_or_compute_layers(bundle, token_id=2)
    # Fake model fills layer L with the constant L.
    assert result.shape == (3, 4)
    np.testing.assert_allclose(result[0], np.zeros(4), atol=1e-3)
    np.testing.assert_allclose(result[2], np.full(4, 2.0), atol=1e-3)
    assert store.contains(2)
    # Second call is served from cache and returns identical data.
    np.testing.assert_allclose(store.get_or_compute_layers(bundle, 2), result, atol=1e-3)


def test_store_get_hidden_state_reads_through_single_layer(tmp_path):
    store = TokenHiddenStore(_make_config(tmp_path, n_layers=3, hidden_dim=4), _FakeTokenizer())
    bundle = SimpleNamespace(model=_FakeModel(n_layers=3, hidden_dim=4))
    vec = store.get_hidden_state(bundle, token_id=3, layer_idx=1)
    np.testing.assert_allclose(vec, np.full(4, 1.0), atol=1e-3)
