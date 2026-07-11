from __future__ import annotations

# Design requirements (moved from PROJECT_DESIGN.md):
# - Config loading must resolve project-relative paths and validate structure.
# - Cache-file helpers must be idempotent and seed default payloads on demand.

import json

import pytest

from src import config as config_mod
from src.utils import attribute_groups_file as agf
from src.utils import layer_neurons_list_file as lnf


def _valid_config():
    return {
        "model": {"model_name_or_path": "/models/llama"},
        "analysis": {"target_layer": 30},
        "output": {"dir": "data/outputs"},
    }


def test_validate_config_accepts_valid():
    config_mod.validate_config(_valid_config())  # no exception


def test_validate_config_missing_top_level_keys():
    with pytest.raises(ValueError, match="missing required top-level keys"):
        config_mod.validate_config({"model": {}})


def test_validate_config_requires_model_path():
    cfg = _valid_config()
    cfg["model"] = {}
    with pytest.raises(ValueError, match="model_name_or_path"):
        config_mod.validate_config(cfg)


def test_validate_config_requires_target_layer():
    cfg = _valid_config()
    cfg["analysis"] = {}
    with pytest.raises(ValueError, match="target_layer"):
        config_mod.validate_config(cfg)


def test_resolve_project_path_absolute_and_relative(tmp_path):
    abs_path = tmp_path / "x.yaml"
    assert config_mod._resolve_project_path(abs_path) == abs_path
    rel = config_mod._resolve_project_path("configs/custom.yaml")
    assert rel.is_absolute()
    assert rel == (config_mod.PROJECT_ROOT / "configs/custom.yaml").resolve()


def test_load_config_reads_and_validates(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "model:\n  model_name_or_path: /m\nanalysis:\n  target_layer: 12\noutput:\n  dir: out\n",
        encoding="utf-8",
    )
    loaded = config_mod.load_config(cfg_path)
    assert loaded["analysis"]["target_layer"] == 12


def test_load_config_rejects_invalid(tmp_path):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text("model:\n  model_name_or_path: /m\n", encoding="utf-8")
    with pytest.raises(ValueError):
        config_mod.load_config(cfg_path)


def test_attribute_groups_file_seeds_default_once(tmp_path):
    path = agf.ensure_attribute_groups_file(tmp_path)
    assert path == agf.attribute_groups_path(tmp_path)
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["groups"][0]["group_name"] == "color_basic"

    # Mutating and re-ensuring must not overwrite an existing file.
    path.write_text('{"groups": []}', encoding="utf-8")
    _, text = agf.load_attribute_groups_text(tmp_path)
    assert json.loads(text)["groups"] == []


def test_default_attribute_groups_payload_shape():
    payload = agf.default_attribute_groups_payload()
    assert "groups" in payload and payload["groups"]


def test_layer_neurons_file_seeds_default_once(tmp_path):
    path = lnf.ensure_layer_neurons_list_file(tmp_path)
    assert path == lnf.layer_neurons_list_path(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = {entry["list_name"] for entry in payload["lists"]}
    assert names == {"example_a", "example_b"}

    path.write_text('{"lists": []}', encoding="utf-8")
    _, text = lnf.load_layer_neurons_list_text(tmp_path)
    assert json.loads(text)["lists"] == []


def test_default_layer_neurons_payload_shape():
    payload = lnf.default_layer_neurons_payload()
    assert payload["lists"][0]["neurons"]
