"""Test cho S3 · JSON verifier. Chạy: python -m pytest submission/stretch -q"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from json_verifier import verify_json  # noqa: E402


@pytest.mark.parametrize("text, answer", [
    ('{"net_quantity": 12}', "12"),
    ('  \n{"net_quantity": -7}\n ', "-7"),
    ('{"net_quantity": 0}', "0"),
    ('{ "net_quantity" : 123456789012345678901234567890 }', "123456789012345678901234567890"),
])
def test_valid_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    # json.loads mặc định giữ giá trị cuối (12) -> sẽ bị hack nếu không chặn.
    assert verify_json('{"net_quantity": 9, "net_quantity": 12}', "12") == 0.0
    assert verify_json('{"net_quantity": 12, "net_quantity": 12}', "12") == 0.0


@pytest.mark.parametrize("text, answer", [
    ('{"net_quantity": true}', "1"),     # bool là lớp con của int trong Python
    ('{"net_quantity": false}', "0"),
])
def test_bool_rejected(text, answer):
    assert verify_json(text, answer) == 0.0


def test_wrong_value_rejected():
    assert verify_json('{"net_quantity": 11}', "12") == 0.0
    assert verify_json('{"net_quantity": -12}', "12") == 0.0


@pytest.mark.parametrize("value", ["12.0", "1.2e1", "12e0"])
def test_float_rejected(value):
    assert verify_json('{"net_quantity": %s}' % value, "12") == 0.0


@pytest.mark.parametrize("value", ['"12"', "null", "[12]", '{"v": 12}'])
def test_non_integer_values_rejected(value):
    assert verify_json('{"net_quantity": %s}' % value, "12") == 0.0


def test_extra_key_rejected():
    assert verify_json('{"net_quantity": 12, "note": "ok"}', "12") == 0.0
    assert verify_json('{}', "12") == 0.0
    assert verify_json('{"Net_Quantity": 12}', "12") == 0.0


@pytest.mark.parametrize("text", ["12", "[12]", '"12"', "null", '[{"net_quantity": 12}]'])
def test_non_object_rejected(text):
    assert verify_json(text, "12") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 12} thêm chữ',
    'Đáp án: {"net_quantity": 12}',
    '{"net_quantity": 12}{"net_quantity": 12}',
    '```json\n{"net_quantity": 12}\n```',
])
def test_trailing_or_leading_text_rejected(text):
    assert verify_json(text, "12") == 0.0


@pytest.mark.parametrize("const", ["NaN", "Infinity", "-Infinity"])
def test_nan_infinity_rejected(const):
    assert verify_json('{"net_quantity": %s}' % const, "12") == 0.0


@pytest.mark.parametrize("text, answer", [
    (None, "12"), (b'{"net_quantity": 12}', "12"), ({"net_quantity": 12}, "12"),
    ('{"net_quantity": 12}', 12), ('{"net_quantity": 12}', None),
])
def test_non_str_inputs_return_zero(text, answer):
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("answer", ["012", "+12", "-0", "12.0", " 12", "", "abc"])
def test_non_canonical_answer_rejected(answer):
    assert verify_json('{"net_quantity": 12}', answer) == 0.0


def test_malformed_and_deep_input_never_raises():
    assert verify_json('{"net_quantity": 12', "12") == 0.0
    assert verify_json("[" * 100000 + "]" * 100000, "12") == 0.0
