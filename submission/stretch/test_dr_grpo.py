"""Test cho S4 · Dr. GRPO, kèm số tính tay trong comment.

Chạy: python -m pytest submission/stretch -q
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dr_grpo import dr_grpo_advantages, dr_grpo_aggregate  # noqa: E402
from rlvr.objectives import aggregate_loss, group_advantages  # noqa: E402


# ---------------------------------------------------------------- advantage

def test_advantages_hand_example():
    # rewards [1, 0, 0, 1], G=4: mean = 2/4 = 0.5
    # A = [1-0.5, 0-0.5, 0-0.5, 1-0.5] = [0.5, -0.5, -0.5, 0.5]
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == pytest.approx([0.5, -0.5, -0.5, 0.5])


def test_advantages_vs_grpo_no_std_division():
    # GRPO chia std mẫu: std([1,0,0,1]) = sqrt(4*0.25/3) = sqrt(1/3) ≈ 0.57735
    # -> 0.5 / (0.57735 + 1e-4) ≈ 0.865875 (khớp docstring của rlvr.objectives).
    # Dr. GRPO giữ nguyên 0.5: không phóng đại nhóm có phương sai nhỏ.
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo[0] == pytest.approx(0.865875430, abs=1e-8)
    assert dr_grpo_advantages([1, 0, 0, 1], 4)[0] == pytest.approx(0.5)


def test_advantages_two_groups():
    # Nhóm 1 [1, 0]: mean 0.5 -> [0.5, -0.5]
    # Nhóm 2 [0.2, 0.8]: mean 0.5 -> [-0.3, 0.3]
    assert dr_grpo_advantages([1, 0, 0.2, 0.8], 2) == pytest.approx([0.5, -0.5, -0.3, 0.3])


def test_scale_invariance_differs_from_grpo():
    # Nhóm "gần như đồng đều" [0.51, 0.49]: Dr. GRPO -> ±0.01 (tín hiệu nhỏ);
    # GRPO chia std ≈ 0.01414 -> ±0.7 (khuếch đại nhiễu nhỏ thành tín hiệu lớn).
    dr = dr_grpo_advantages([0.51, 0.49], 2)
    grpo, _ = group_advantages([0.51, 0.49], 2)
    assert dr == pytest.approx([0.01, -0.01])
    assert abs(grpo[0]) > 0.6


@pytest.mark.parametrize("rewards, G", [([1, 1, 1, 1], 4), ([0, 0, 0.5, 0.5], 2), ([3.0], 1)])
def test_constant_groups_zero_advantage(rewards, G):
    # Nhóm hằng: r_i = mean -> A_i = 0 (không có tín hiệu học).
    assert dr_grpo_advantages(rewards, G) == [0.0] * len(rewards)


def test_advantages_empty():
    assert dr_grpo_advantages([], 4) == []


@pytest.mark.parametrize("rewards, G", [
    ([1, 0, 1], 2),             # không chia hết
    ([1, 0], 0),                # G không dương
    ([1, 0], True),             # G là bool
    ([1, 0], 2.0),              # G là float
    ([True, False], 2),         # reward bool
    ([1, float("nan")], 2),     # không hữu hạn
    ([1, float("inf")], 2),
    ([1, "0"], 2),              # chuỗi
    ("10", 1),                  # không phải list
])
def test_advantages_validation(rewards, G):
    with pytest.raises(ValueError):
        dr_grpo_advantages(rewards, G)


# ---------------------------------------------------------------- aggregate

def test_aggregate_hand_example_vs_grpo_dapo():
    per_token = [[-1], [1, 1, 1, 5]]
    mask = [[1], [1, 1, 1, 0]]
    # Token giữ lại: hàng 0 -> [-1]; hàng 1 -> [1, 1, 1] (token 5 bị mask).
    # GRPO: mean(-1/1, 3/3) = mean(-1, 1) = 0.0
    # DAPO: (-1 + 3) / (1 + 3) = 2/4 = 0.5
    # Dr. GRPO: (-1 + 3) / (2 completion * max_len 4) = 2/8 = 0.25
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate(per_token, mask, 4) == pytest.approx(0.25)


def _token_weight(fn, per_token, mask, row, col):
    """Trọng số của một token = đạo hàm của loss gộp theo token đó.

    Cả ba hàm gộp đều tuyến tính theo token loss, nên sai phân với bước 1
    cho đúng đạo hàm.
    """
    bumped = [list(r) for r in per_token]
    bumped[row][col] += 1.0
    return fn(bumped, mask) - fn(per_token, mask)


def test_length_bias_grpo_vs_dr_grpo():
    # Một completion ngắn (1 token) và một completion dài (4 token), cùng mask 1.
    # GRPO: loss = 0.5 * (mean hàng 0) + 0.5 * (mean hàng 1)
    #   -> trọng số token ngắn = 1/(2*1) = 0.5, token dài = 1/(2*4) = 0.125
    #   => token trong câu ngắn nặng gấp 4 lần: với advantage âm, câu dài sai
    #      bị phạt nhẹ hơn trên mỗi token -> mô hình có xu hướng sinh dài khi sai.
    # Dr. GRPO (max_len=4): mọi token có trọng số 1/(2*4) = 0.125.
    per_token = [[0.0], [0.0, 0.0, 0.0, 0.0]]
    mask = [[1], [1, 1, 1, 1]]

    def grpo(p, m):
        return aggregate_loss(p, m, "grpo")

    def dr(p, m):
        return dr_grpo_aggregate(p, m, 4)

    grpo_short = _token_weight(grpo, per_token, mask, 0, 0)
    grpo_long = _token_weight(grpo, per_token, mask, 1, 2)
    dr_short = _token_weight(dr, per_token, mask, 0, 0)
    dr_long = _token_weight(dr, per_token, mask, 1, 2)

    assert grpo_short == pytest.approx(0.5)
    assert grpo_long == pytest.approx(0.125)
    assert grpo_short != pytest.approx(grpo_long)
    assert dr_short == pytest.approx(0.125)
    assert dr_long == pytest.approx(0.125)


def test_aggregate_masked_tokens_ignored():
    # Token mask 0 không đóng góp: (2 + 4) / (1 * 3) = 2.0
    assert dr_grpo_aggregate([[2, 100, 4]], [[1, 0, 1]], 3) == pytest.approx(2.0)


def test_aggregate_all_masked_and_empty():
    # Toàn mask 0 -> tử số 0 -> 0.0; batch rỗng -> 0.0
    assert dr_grpo_aggregate([[1, 2], []], [[0, 0], []], 2) == 0.0
    assert dr_grpo_aggregate([], [], 4) == 0.0


@pytest.mark.parametrize("per_token, mask, max_len", [
    ([[1, 2]], [[1]], 4),                   # lệch độ dài hàng
    ([[1], [2]], [[1]], 4),                 # lệch số hàng
    ([[1, 2, 3]], [[1, 1, 1]], 2),          # hàng dài hơn max_len
    ([[1]], [[1]], 0),                      # max_len không dương
    ([[1]], [[1]], True),                   # max_len bool
    ([[1]], [[1]], 4.0),                    # max_len float
    ([[True]], [[1]], 4),                   # loss bool
    ([[float("nan")]], [[1]], 4),           # loss NaN
    ([[float("inf")]], [[1]], 4),           # loss inf
    ([[1]], [[2]], 4),                      # mask ngoài {0, 1}
    ([[1]], [[True]], 4),                   # mask bool
    ([[1]], [[1.0]], 4),                    # mask float
    ([1], [1], 4),                          # không lồng nhau
])
def test_aggregate_validation(per_token, mask, max_len):
    with pytest.raises(ValueError):
        dr_grpo_aggregate(per_token, mask, max_len)


def test_aggregate_result_is_finite_float():
    out = dr_grpo_aggregate([[0.1, 0.2], [0.3]], [[1, 1], [1]], 2)
    assert isinstance(out, float) and math.isfinite(out)
    # (0.1 + 0.2 + 0.3) / (2 * 2) = 0.15
    assert out == pytest.approx(0.15)
