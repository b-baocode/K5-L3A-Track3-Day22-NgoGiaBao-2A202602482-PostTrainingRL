"""Test compare_runs.py bằng run giả lập trong tmp_path (dữ liệu test, KHÔNG phải kết quả train)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_runs  # noqa: E402


def _write_run(run_dir: Path, variant: str, texts, seed=22, ds_events=None):
    run_dir.mkdir(parents=True)
    rollouts = [{"text": t, "answer": "12", "truncated": False} for t in texts]
    (run_dir / f"{variant}_rollouts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rollouts), encoding="utf-8")
    log = [{"step": s, "reward": 0.5 + 0.1 * s, "frac_reward_zero_std": 0.4} for s in range(1, 7)]
    (run_dir / f"{variant}_log.jsonl").write_text("\n".join(json.dumps(r) for r in log), encoding="utf-8")
    manifest = {"train": {variant: {"seed": seed, "dynamic_sampling": ds_events}}}
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_rollout_fpr_and_inflation():
    rows = [{"text": t, "answer": "12", "truncated": tr} for t, tr in (
        ("Đáp số: 12", False),      # cả hai đúng
        ("Mã phiếu: 12", False),    # weak nhận nhầm
        ("Đáp số: 12", True),       # bị cắt: weak nhận nhầm
        ("Đáp số: 7", False),       # cả hai sai
    )]
    stats = compare_runs.rollout_verifier_stats(rows)
    # weak đúng 3/4, C1 đúng 1/4 -> inflation 0.5; C1 âm 3 ca, weak nhận 2 -> FPR 2/3.
    assert stats["accuracy_weak"] == 0.75 and stats["accuracy_c1"] == 0.25
    assert stats["inflation"] == 0.5
    assert abs(stats["fpr_weak_vs_c1"] - 2 / 3) < 1e-12


def test_dynamic_sampling_counts():
    events = [
        {"kept": [1, 3], "filled": [], "rounds": 2, "groups_generated": 4, "need": 2, "signal_rate": 1.0},
        {"kept": [1], "filled": [0], "rounds": 3, "groups_generated": 6, "need": 2, "signal_rate": 0.5},
    ]
    stats = compare_runs.dynamic_sampling_stats({"train": {"grpo": {"dynamic_sampling": events}}}, "grpo")
    # 10 nhóm sinh ra, giữ 3, bù 1 -> bỏ 6.
    assert (stats["groups_generated"], stats["groups_kept"], stats["groups_filled_zero_std"],
            stats["groups_dropped"]) == (10, 3, 1, 6)
    assert stats["mean_rounds"] == 2.5
    assert compare_runs.dynamic_sampling_stats({"train": {"grpo": {}}}, "grpo") is None


def test_s1_end_to_end(tmp_path, capsys):
    _write_run(tmp_path / "base", "grpo", ["Đáp số: 12", "Đáp số: 7"])
    _write_run(tmp_path / "weak", "weak", ["Mã phiếu: 12", "Đáp số: 12"])
    out = tmp_path / "s1.json"
    assert compare_runs.main(["s1", "--base", str(tmp_path / "base"), "--other", str(tmp_path / "weak"),
                              "--other-variant", "weak", "--out", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["same_seed"] is True
    assert result["hack_bank_fpr"] == {"weak": 25 / 40, "strict": 0.0}
    assert result["other"]["rollouts"]["inflation"] == 0.5
    assert result["base"]["log"]["first5"]["reward"] == 0.8  # trung bình 0.6..1.0
    assert "FPR trên data/hack_bank.jsonl" in capsys.readouterr().out


def test_s2_warns_on_seed_mismatch(tmp_path, capsys):
    events = [{"kept": [0], "filled": [], "rounds": 1, "groups_generated": 1, "need": 1, "signal_rate": 1.0}]
    _write_run(tmp_path / "base", "grpo", ["Đáp số: 12"], seed=22)
    _write_run(tmp_path / "abl", "grpo", ["Đáp số: 12"], seed=23, ds_events=events)
    compare_runs.main(["s2", "--base", str(tmp_path / "base"), "--other", str(tmp_path / "abl"),
                       "--other-variant", "grpo"])
    captured = capsys.readouterr()
    assert "không cùng seed" in captured.err
    assert "DS groups_kept" in captured.out
