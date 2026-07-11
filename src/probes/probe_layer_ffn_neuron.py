from __future__ import annotations

from typing import Any

import torch

from ..runtime_api import get_or_start_runtime_api
from ..utils.hooks import (
    build_ffn_post_silu_neuron_output_matrix,
    build_ffn_post_silu_neuron_output_vector,
    starting_from_middle_layer,
)
from ..utils.tokenizer import resolve_bootstrap_token_id
from .probe_layer_neuron import run_starting_from_middle_layer_probe


def run_single_ffn_neuron_from_layer_probe(
    *,
    config: dict[str, Any],
    layer_idx: int,
    ffn_neuron_idx: int,
    activation_value: float,
    input_ids_override: torch.Tensor | None = None,
    bundle_override=None,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        if bundle_override is not None:
            bundle = bundle_override
        else:
            api = get_or_start_runtime_api(config)
            bundle = api.get_bundle()
        model = bundle.model
        hidden_vec = build_ffn_post_silu_neuron_output_vector(
            model,
            layer_idx=int(layer_idx),
            neuron_idx=int(ffn_neuron_idx),
            activation_value=float(activation_value),
        )
        return run_starting_from_middle_layer_probe(
            word=None,
            config=config,
            start_layer_idx=int(layer_idx),
            hidden_state=hidden_vec,
            input_ids_override=input_ids_override,
            bundle_override=bundle,
        )
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


def run_multi_ffn_neurons_from_layer_probe(
    *,
    config: dict[str, Any],
    layer_idx: int,
    ffn_neuron_indices: list[int],
    activation_value: float,
    input_ids_override: torch.Tensor | None = None,
    base_hidden_sequence: torch.Tensor | None = None,
    bundle_override=None,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        if not ffn_neuron_indices:
            return None, "ffn_neuron_indices is empty"
        if bundle_override is not None:
            bundle = bundle_override
        else:
            api = get_or_start_runtime_api(config)
            bundle = api.get_bundle()
        model = bundle.model

        hidden_matrix = build_ffn_post_silu_neuron_output_matrix(
            model,
            layer_idx=int(layer_idx),
            neuron_indices=[int(x) for x in ffn_neuron_indices],
            activation_value=float(activation_value),
        )

        bsz = int(hidden_matrix.shape[0])
        device = next(model.parameters()).device
        hidden_dtype = hidden_matrix.dtype
        if input_ids_override is not None:
            input_tensor = input_ids_override.to(device=device, dtype=torch.long)
            if input_tensor.ndim == 1:
                input_tensor = input_tensor.unsqueeze(0)
            if int(input_tensor.shape[0]) == 1 and bsz > 1:
                input_tensor = input_tensor.expand(bsz, -1).contiguous()
            elif int(input_tensor.shape[0]) != bsz:
                return None, (
                    f"input_ids_override batch mismatch: expected 1 or {bsz}, got {int(input_tensor.shape[0])}"
                )
        else:
            try:
                bos_id = resolve_bootstrap_token_id(bundle.tokenizer)
            except ValueError:
                return None, "Tokenizer does not provide bootstrap token id"
            input_tensor = torch.full((bsz, 1), int(bos_id), dtype=torch.long, device=device)

        if base_hidden_sequence is not None:
            base_seq = base_hidden_sequence.to(device=device, dtype=hidden_dtype)
            if base_seq.ndim == 2:
                base_seq = base_seq.unsqueeze(0)
            if base_seq.ndim != 3:
                return None, f"base_hidden_sequence must be [B,S,H] or [S,H], got shape={tuple(base_seq.shape)}"
            if int(base_seq.shape[0]) == 1 and bsz > 1:
                base_seq = base_seq.expand(bsz, -1, -1).clone()
            elif int(base_seq.shape[0]) != bsz:
                return None, (
                    f"base_hidden_sequence batch mismatch: expected 1 or {bsz}, got {int(base_seq.shape[0])}"
                )
            if int(base_seq.shape[2]) != int(hidden_matrix.shape[1]):
                return None, (
                    f"base_hidden_sequence hidden mismatch: expected {int(hidden_matrix.shape[1])}, got {int(base_seq.shape[2])}"
                )
            hidden_full = base_seq
            hidden_full[:, -1, :] = hidden_full[:, -1, :] + hidden_matrix
        else:
            hidden_full = hidden_matrix.unsqueeze(1)

        result = starting_from_middle_layer(
            model,
            start_layer_idx=int(layer_idx),
            hidden_state=hidden_full,
            input_ids=input_tensor,
            output_hidden_states=True,
            return_dict=True,
        )
        return {"bundle": bundle, "result": result}, None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)
