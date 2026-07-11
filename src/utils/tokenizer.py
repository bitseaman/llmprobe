from __future__ import annotations


def resolve_bootstrap_token_id(tokenizer) -> int:
    bos_id = tokenizer.bos_token_id
    if bos_id is not None:
        return int(bos_id)
    encoded = tokenizer.encode("", add_special_tokens=True)
    if encoded:
        return int(encoded[0])
    raise ValueError("Tokenizer does not provide a BOS/special token for bootstrap input.")


def token_is_word_like(tokenizer, token_id: int) -> bool:
    token = str(tokenizer.convert_ids_to_tokens(int(token_id)))
    if not token or (token.startswith("<|") and token.endswith("|>")):
        return False
    text = str(tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False))
    return bool(text and text.strip())
