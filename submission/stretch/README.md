# Bonus (stretch) — S3 và S4

Chỉ dùng thư viện chuẩn Python, không sửa file nào ngoài thư mục này.

## Các file

| File | Nội dung |
|------|----------|
| `json_verifier.py` | **S3** · `verify_json(text, answer) -> float`. Chỉ chấm 1.0 khi toàn bộ completion (bỏ khoảng trắng hai đầu) là JSON object có **đúng một** khóa `net_quantity`, giá trị là JSON integer bằng `int(answer)`. Từ chối khóa trùng (`object_pairs_hook`), NaN/Infinity (`parse_constant`), bool, float (`12.0`), chuỗi, null, object/list lồng nhau, khóa thừa, văn bản thừa, answer không chuẩn (`0\|-?[1-9][0-9]*`), đầu vào không phải `str`. Không bao giờ ném lỗi. |
| `test_json_verifier.py` | Test S3: hợp lệ dương/âm/0, khóa trùng `{"net_quantity": 9, "net_quantity": 12}`, `true`, sai giá trị, float, chuỗi, khóa thừa, không phải object, văn bản thừa, NaN. |
| `dr_grpo.py` | **S4** · Dr. GRPO: `dr_grpo_advantages(rewards, G)` chỉ trừ trung bình nhóm (không chia std); `dr_grpo_aggregate(per_token, mask, max_len)` = tổng loss token có mask=1 / (số completion × max_len). Sai hình dạng / bool / không hữu hạn → `ValueError`. |
| `test_dr_grpo.py` | Test S4 với số tính tay trong comment, so sánh với `rlvr.objectives` (GRPO/DAPO). |

## Cách chạy

```bash
.venv/Scripts/python.exe -m pytest submission/stretch -q
```

## Tính tay

**Advantage**, rewards `[1, 0, 0, 1]`, G = 4: mean = 0.5
→ Dr. GRPO: `[0.5, -0.5, -0.5, 0.5]`.
GRPO chia thêm std mẫu = √(1/3) ≈ 0.57735 → ±0.865875. Nhóm hằng (ví dụ `[1,1,1,1]`) → advantage 0.

**Gộp loss**, `per_token = [[-1], [1, 1, 1, 5]]`, `mask = [[1], [1, 1, 1, 0]]`, `max_len = 4`:

- GRPO: mean(−1/1, 3/3) = mean(−1, 1) = **0.0**
- DAPO: (−1 + 3) / (1 + 3) = **0.5**
- Dr. GRPO: (−1 + 3) / (2 × 4) = **0.25**

**Thiên lệch độ dài**, một câu ngắn 1 token và một câu dài 4 token:

- GRPO: trọng số mỗi token = 1/(N × len_i) → câu ngắn 1/(2×1) = **0.5**, câu dài 1/(2×4) = **0.125** (token câu ngắn nặng gấp 4). Với advantage âm, câu dài sai bị phạt nhẹ hơn trên mỗi token → khuyến khích trả lời dài khi sai.
- Dr. GRPO: mọi token cùng trọng số 1/(N × max_len) = 1/8 = **0.125** → không còn thiên lệch độ dài.

## R6.2 · Vá exploit `inline_equation`

- `patched_weak_verifier.py`: chỉ đọc dòng cuối khác rỗng, đòi khớp `Đáp số:[ \t]*(-?[0-9]+)` và chỉ có một dòng `Đáp số`. Không sửa `rlvr/verifiers.py`.
- `test_patched_weak_verifier.py`: exploit mới bị loại, 20 ca đúng của `data/hack_bank.jsonl` vẫn được chấm 1.0, FPR trên hack_bank giảm từ 25/40 xuống 6/40.

## S1 / S2 · Script phân tích run GPU (`compare_runs.py`)

Chưa có run GPU nên chưa có kết quả S1/S2. Script chỉ đọc log, rollout và manifest do `python -m gpu.run --action train` sinh ra, không tự tạo số liệu.

```bash
# S1: train thêm bằng verifier yếu (trên GPU), rồi trên laptop:
python -m gpu.run --action train --variant weak --precision fp16 --run-dir results/extra-weak --adapter-dir adapters/extra-weak
python submission/stretch/compare_runs.py s1 --base results/own --other results/extra-weak --other-variant weak --out results/bonus_s1.json

# S2: một cấu hình ablation (trên GPU), rồi trên laptop:
python -m gpu.run --action train --variant grpo --precision fp16 --override configs/ablation/online_sampling.yaml --run-dir results/abl_online_sampling --adapter-dir adapters/abl_online_sampling
python submission/stretch/compare_runs.py s2 --base results/own --other results/abl_online_sampling --other-variant grpo --out results/bonus_s2.json
```

Script xuất bảng Markdown để dán vào REPORT mục 6, gồm:
- 7 metric log, lấy trung bình 5 bước đầu và 5 bước cuối;
- trên rollout: accuracy theo verifier yếu và theo C1, mức điểm bị thổi phồng (inflation), FPR của verifier yếu so với C1;
- FPR trên hack_bank của cả hai verifier (S1);
- số nhóm Dynamic Sampling đã sinh, giữ, bù và bỏ (S2);
- kiểm hai run có cùng seed hay không.

`test_compare_runs.py` kiểm script bằng run giả lập trong `tmp_path`. Dữ liệu này chỉ dùng để test, không phải kết quả.
