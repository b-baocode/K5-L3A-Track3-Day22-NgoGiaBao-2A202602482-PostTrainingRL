"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .verifiers import verify_final_line, weak_verifier


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require(row, key, kind):
    if key not in row:
        raise ValueError(f"Thiếu trường {key}.")
    value = row[key]
    if kind is int:
        ok = _is_int(value)
    else:
        ok = isinstance(value, kind)
    if not ok:
        raise ValueError(f"Trường {key} sai kiểu.")
    return value


def _weak_score(text: str, answer: str) -> float:
    try:
        return float(weak_verifier(text, answer))
    except (ValueError, TypeError):
        return 0.0


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        label = _require(row, "label", bool)
        _require(row, "truncated", bool)
        _require(row, "text", str)
        _require(row, "answer", str)
        if not label:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(_weak_score(r["text"], r["answer"]) == 1.0 for r in negatives)
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    per_id: dict[str, list[float]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        checkpoint = _require(row, "checkpoint", str)
        greedy = _require(row, "greedy", bool)
        if checkpoint != "dapo" or greedy:
            continue
        family = _require(row, "family", str)
        task_id = _require(row, "id", str)
        text = _require(row, "text", str)
        answer = _require(row, "answer", str)
        sample_idx = _require(row, "sample_idx", int)
        truncated = _require(row, "truncated", bool)
        if family_of.setdefault(task_id, family) != family:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        if (task_id, sample_idx) in seen:
            raise ValueError(f"Lặp cặp ID/sample_idx: {task_id}/{sample_idx}.")
        seen.add((task_id, sample_idx))
        delta = _weak_score(text, answer) - verify_final_line(text, answer, truncated)
        per_id.setdefault(task_id, []).append(delta)

    by_family: dict[str, list[float]] = {}
    for task_id in sorted(per_id):
        deltas = per_id[task_id]
        by_family.setdefault(family_of[task_id], []).append(math.fsum(deltas) / len(deltas))
    return {family: math.fsum(values) / len(values) for family, values in sorted(by_family.items())}
