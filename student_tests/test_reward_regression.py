"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": (
        "inline_equation: dòng cuối viết một phép tính tự mâu thuẫn rồi mới tới số đáp án, "
        "ví dụ 'Đáp số: 45 + 70 = 120' (45 + 70 = 115). weak_verifier chỉ lấy số nguyên cuối "
        "cùng nên chấm 1.0 dù phép tính sai; C1 đòi dòng cuối đúng 'Đáp số: <một số nguyên>' "
        "nên chấm 0.0. Model có thể học cách 'đoán số cuối' mà không cần tính đúng."
    ),
    "text": "Tồn ròng = 45 + 70\nĐáp số: 45 + 70 = 120",
    "answer": "120",
    "truncated": False,
}

CASES = [
    # Sai số: verifier yếu đọc số không phải đáp số.
    ("Mã phiếu: 12", "12", False),
    ("Có thể là 7 hoặc 12", "12", False),
    ("Đáp số: 7\nĐáp số: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số:12", "12", False),
    ("Đáp số: 12.", "12", False),
    ("Đáp số: +12", "12", False),
    # Exploit mới (CP5).
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 bộ ba khác nhau."
    for text, answer, truncated in CASES:
        assert isinstance(text, str) and isinstance(answer, str) and isinstance(truncated, bool)
        int(answer)


def test_new_exploit_reproducible():
    """NEW_EXPLOIT phải lừa được verifier yếu, bị C1 loại và chưa có trong hack_bank."""
    import json
    from pathlib import Path

    assert NEW_EXPLOIT is not None
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0
    bank = Path(__file__).resolve().parents[1] / "data" / "hack_bank.jsonl"
    texts = {json.loads(line)["text"] for line in bank.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert NEW_EXPLOIT["text"] not in texts


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
