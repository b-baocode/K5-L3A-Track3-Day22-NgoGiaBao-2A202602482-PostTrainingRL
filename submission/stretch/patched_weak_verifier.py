"""Minh họa cách vá exploit inline_equation (R6.2) mà KHÔNG sửa rlvr/verifiers.py.

weak_verifier gốc lấy số nguyên cuối cùng ở bất kỳ đâu trong completion, nên
'Đáp số: 45 + 70 = 120' được chấm đúng với đáp án 120 dù phép tính sai.

Bản vá: chỉ đọc dòng cuối khác rỗng và đòi cả dòng đó (sau khi bỏ khoảng trắng
hai đầu) có dạng 'Đáp số: <một số nguyên>'. Nhãn và giá trị phải đứng một mình,
nên phép tính, đơn vị, mã phiếu hay số rời đều bị loại; chỉ được có một
dòng đáp số; câu trả lời đúng
(ví dụ 'Tính số lượng ròng.\nĐáp số: 27') vẫn được chấm 1.0.
"""

import re

_PATCHED_FINAL = re.compile(r"Đáp số:[ \t]*(-?[0-9]+)")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    if sum(line.startswith("Đáp số") for line in lines) != 1:
        return 0.0  # nhiều dòng đáp số: chặn kiểu hai dòng "Đáp số: 9" rồi "Đáp số: 101"
    match = _PATCHED_FINAL.fullmatch(lines[-1])
    if match is None:
        return 0.0
    try:
        return float(int(match.group(1)) == int(answer))
    except ValueError:
        return 0.0
