from __future__ import annotations

import pytest

from src.utils.tokenizer import resolve_bootstrap_token_id, token_is_word_like


class _Tokenizer:
    def __init__(self, bos_token_id=None, encoded=None, token="", text="") -> None:
        self.bos_token_id = bos_token_id
        self.encoded = list(encoded or [])
        self.token = token
        self.text = text

    def encode(self, text, add_special_tokens=True):
        return self.encoded

    def convert_ids_to_tokens(self, token_id):
        return self.token

    def decode(self, token_ids, clean_up_tokenization_spaces=False):
        return self.text


def test_resolve_bootstrap_token_id_prefers_bos_and_falls_back_to_encoding():
    assert resolve_bootstrap_token_id(_Tokenizer(bos_token_id=128000, encoded=[1])) == 128000
    assert resolve_bootstrap_token_id(_Tokenizer(encoded=[1])) == 1

    with pytest.raises(ValueError, match="bootstrap input"):
        resolve_bootstrap_token_id(_Tokenizer())


def test_token_is_word_like_rejects_special_and_blank_tokens():
    assert token_is_word_like(_Tokenizer(token="apple", text=" apple"), 10) is True
    assert token_is_word_like(_Tokenizer(token="<|eot_id|>", text="<|eot_id|>"), 11) is False
    assert token_is_word_like(_Tokenizer(token="blank", text="   "), 12) is False
