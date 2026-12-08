"""S3 · Verifier cho đầu ra JSON có đúng một trường ``net_quantity``.

Chỉ dùng thư viện chuẩn. Hàm ``verify_json`` không bao giờ ném lỗi: mọi
đầu vào sai kiểu hoặc không phân tích được đều trả 0.0.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")
_KEY = "net_quantity"


class _Reject(ValueError):
    """Lỗi nội bộ: completion không hợp lệ."""


def _no_duplicates(pairs):
    """object_pairs_hook: từ chối khóa trùng thay vì giữ giá trị cuối."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise _Reject(f"khóa trùng: {key!r}")
        obj[key] = value
    return obj


def _no_constants(name):
    """parse_constant: từ chối NaN, Infinity, -Infinity."""
    raise _Reject(f"hằng số không hợp lệ: {name}")


def verify_json(text: str, answer: str) -> float:
    """Trả 1.0 nếu toàn bộ completion là ``{"net_quantity": <int>}`` đúng đáp án.

    - text và answer phải là str; answer phải là số nguyên chuẩn
      (``0|-?[1-9][0-9]*``), nếu không trả 0.0.
    - Bỏ khoảng trắng hai đầu; phần còn lại phải là đúng một JSON object
      (không văn bản thừa trước/sau).
    - Object có đúng một khóa ``net_quantity``; khóa trùng bị từ chối.
    - Giá trị phải là JSON integer: từ chối bool, float (kể cả 12.0, 1e1),
      chuỗi, null, list/object lồng nhau, NaN/Infinity.
    """
    try:
        if not isinstance(text, str) or not isinstance(answer, str):
            return 0.0
        if not _CANONICAL_INT.fullmatch(answer):
            return 0.0
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                          parse_constant=_no_constants)
        if not isinstance(data, dict) or set(data) != {_KEY}:
            return 0.0
        value = data[_KEY]
        if type(value) is not int:  # loại bool (lớp con của int) và float
            return 0.0
        return 1.0 if value == int(answer) else 0.0
    except Exception:  # JSONDecodeError, _Reject, RecursionError, ...
        return 0.0
