"""Bonus S3: Strict JSON verifier for {'net_quantity': <int>}."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_nonfinite(constant: str) -> object:
    raise ValueError(f"Non-finite JSON constant not allowed: {constant!r}")


def parse_json_net_quantity(text: str) -> int | None:
    """Parse a strict JSON object containing only integer field `net_quantity`.

    Rejects duplicate keys, booleans, floats, strings, extra keys, and malformed JSON.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(
            stripped,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return None
    value = parsed["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 iff `text` is strict JSON with `net_quantity == int(answer)` and not truncated."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or not _CANONICAL_INT_RE.match(answer):
        return 0.0
    value = parse_json_net_quantity(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
