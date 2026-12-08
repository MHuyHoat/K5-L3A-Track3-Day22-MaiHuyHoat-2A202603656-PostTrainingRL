"""Tests for Bonus S3 strict JSON verifier."""

import pytest

from submission.stretch.s3_json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('  {\n  "net_quantity": -24\n}  ', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
    ],
)
def test_json_valid_cases(text, answer, expected):
    assert verify_json_net_quantity(text, answer, False) == expected
    assert parse_json_net_quantity(text) == int(answer)


def test_json_rejects_duplicate_keys():
    payload = '{"net_quantity": 12, "net_quantity": 135}'
    assert parse_json_net_quantity(payload) is None
    assert verify_json_net_quantity(payload, "135", False) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
        ('{"net_quantity": 12.0}', "12"),
        ('{"net_quantity": "12"}', "12"),
        ('{"net_quantity": null}', "0"),
        ('{"net_quantity": 99}', "12"),
        ('{"net_quantity": 12, "extra": 1}', "12"),
        ('{"value": 12}', "12"),
        ('Đáp số: 12', "12"),
        ('{"net_quantity": 12', "12"),
    ],
)
def test_json_rejects_invalid_types_and_values(text, answer):
    assert verify_json_net_quantity(text, answer, False) == 0.0


def test_json_rejects_truncated():
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", True) == 0.0
