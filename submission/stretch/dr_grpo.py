"""S4 · Biến thể objective: Dr. GRPO ("GRPO Done Right", Liu et al., 2025).

Hai thay đổi so với GRPO gốc:
1. Advantage chỉ trừ trung bình nhóm, KHÔNG chia std nhóm
   (bỏ thiên lệch theo độ khó câu hỏi).
2. Gộp loss bằng hằng số chuẩn hóa ``num_completions * max_len`` thay vì
   chia theo độ dài từng completion (bỏ thiên lệch theo độ dài).

Chỉ dùng thư viện chuẩn.
"""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """A_i = r_i - mean(nhóm chứa i). Nhóm là G phần tử liên tiếp.

    rewards là list/tuple số hữu hạn (không bool), G là int dương và
    len(rewards) chia hết cho G; sai thì ValueError. List rỗng trả [].
    Ví dụ [1, 0, 0, 1], G=4 -> mean 0.5 -> [0.5, -0.5, -0.5, 0.5].
    """
    if not isinstance(rewards, (list, tuple)) or not all(_is_number(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn (không bool).")
    if not _is_int(G) or G <= 0:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    advantages: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start:start + G]]
        mean = math.fsum(group) / G
        advantages.extend(r - mean for r in group)
    return advantages


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]],
                      max_len: int) -> float:
    """Loss = tổng token loss có mask=1 / (số completion * max_len).

    per_token và mask là list lồng nhau cùng hình dạng; token loss là số
    hữu hạn, mask là int 0/1, max_len là int dương và mỗi hàng dài không
    quá max_len. Sai thì ValueError. Batch rỗng trả 0.0.
    Mẫu số là hằng số nên mỗi token có cùng trọng số 1/(N*max_len),
    bất kể completion dài hay ngắn.
    Ví dụ [[-1],[1,1,1,5]], mask [[1],[1,1,1,0]], max_len=4
    -> (-1 + 3) / (2 * 4) = 0.25.
    """
    if not _is_int(max_len) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, (list, tuple)) or not isinstance(mask, (list, tuple)):
        raise ValueError("per_token và mask phải là list lồng nhau.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    kept: list[float] = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, (list, tuple)) or not isinstance(flags, (list, tuple)):
            raise ValueError("Mỗi hàng phải là list.")
        if len(losses) != len(flags):
            raise ValueError("Hàng loss và mask phải cùng độ dài.")
        if len(losses) > max_len:
            raise ValueError("Hàng dài hơn max_len.")
        if not all(_is_number(x) for x in losses):
            raise ValueError("Token loss phải là số hữu hạn (không bool).")
        if not all(_is_int(m) and m in (0, 1) for m in flags):
            raise ValueError("mask chỉ gồm int 0 hoặc 1.")
        kept.extend(float(x) for x, m in zip(losses, flags) if m == 1)
    if not per_token:
        return 0.0
    return math.fsum(kept) / (len(per_token) * max_len)
