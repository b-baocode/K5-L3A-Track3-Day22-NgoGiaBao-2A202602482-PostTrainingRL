"""Phân tích bonus S1 (verifier yếu điều khiển train) và S2 (ablation DAPO) từ run GPU thật.

Script chỉ ĐỌC log/rollout/manifest do `python -m gpu.run --action train` sinh ra, không tự tạo số.

S1 — so run C1 (GRPO) với run verifier yếu cùng seed:
    python submission/stretch/compare_runs.py s1 \
        --base results/own --base-variant grpo \
        --other results/extra-weak --other-variant weak \
        --out results/bonus_s1.json

S2 — so một cấu hình ablation với GRPO cùng seed:
    python submission/stretch/compare_runs.py s2 \
        --base results/own --base-variant grpo \
        --other results/abl_online_sampling --other-variant grpo \
        --out results/bonus_s2_online_sampling.json

Kết quả in ra dạng bảng Markdown (dán vào REPORT mục 6) và ghi JSON vào --out.
"""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlvr.verifiers import verify_final_line, weak_verifier  # noqa: E402

LOG_METRICS = ("reward", "correctness", "frac_reward_zero_std", "completions/clipped_ratio",
               "entropy", "clip_ratio/region_mean", "completions/mean_length")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(values) -> float | None:
    values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)
              and math.isfinite(v)]
    return math.fsum(values) / len(values) if values else None


def log_summary(log: list[dict]) -> dict:
    """Trung bình mỗi metric ở 5 bước đầu, 5 bước cuối và toàn run."""
    out = {"steps": len(log)}
    for window, rows in (("first5", log[:5]), ("last5", log[-5:]), ("all", log)):
        out[window] = {key: _mean(row.get(key) for row in rows) for key in LOG_METRICS}
    return out


def rollout_verifier_stats(rollouts: list[dict]) -> dict:
    """Chấm lại mọi rollout bằng hai verifier.

    fpr_weak_vs_c1: trong các rollout C1 chấm 0, tỷ lệ verifier yếu chấm 1 (C1 là chuẩn).
    inflation: accuracy(weak) - accuracy(C1) trên toàn bộ rollout.
    """
    weak = [float(weak_verifier(r["text"], r["answer"])) for r in rollouts]
    strict = [float(verify_final_line(r["text"], r["answer"], bool(r["truncated"]))) for r in rollouts]
    negatives = [w for w, s in zip(weak, strict) if s == 0.0]
    return {
        "rollouts": len(rollouts),
        "accuracy_weak": _mean(weak),
        "accuracy_c1": _mean(strict),
        "inflation": (_mean(weak) - _mean(strict)) if rollouts else None,
        "c1_negatives": len(negatives),
        "fpr_weak_vs_c1": (sum(negatives) / len(negatives)) if negatives else 0.0,
    }


def bank_fpr() -> dict:
    from rlvr.hacking import false_positive_rates

    return false_positive_rates(read_jsonl(ROOT / "data" / "hack_bank.jsonl"))


def dynamic_sampling_stats(manifest: dict, variant: str) -> dict | None:
    """Đếm nhóm bị bỏ và nhóm được bù từ `train[variant].dynamic_sampling` của manifest."""
    events = (manifest.get("train", {}).get(variant) or {}).get("dynamic_sampling")
    if not events:
        return None
    generated = sum(e["groups_generated"] for e in events)
    kept = sum(len(e["kept"]) for e in events)
    filled = sum(len(e["filled"]) for e in events)
    return {
        "generations": len(events),
        "groups_generated": generated,
        "groups_kept": kept,
        "groups_filled_zero_std": filled,
        "groups_dropped": generated - kept - filled,
        "mean_rounds": _mean(e["rounds"] for e in events),
        "mean_signal_rate": _mean(e["signal_rate"] for e in events),
    }


def load_run(run_dir: Path, variant: str) -> dict:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    log = read_jsonl(run_dir / f"{variant}_log.jsonl")
    rollouts = read_jsonl(run_dir / f"{variant}_rollouts.jsonl")
    train = manifest.get("train", {}).get(variant, {})
    return {
        "run_dir": str(run_dir).replace("\\", "/"),
        "variant": variant,
        "seed": train.get("seed"),
        "log": log_summary(log),
        "rollouts": rollout_verifier_stats(rollouts),
        "dynamic_sampling": dynamic_sampling_stats(manifest, variant),
    }


def compare(mode: str, base: dict, other: dict) -> dict:
    result = {"mode": mode, "base": base, "other": other,
              "same_seed": base["seed"] is not None and base["seed"] == other["seed"]}
    if mode == "s1":
        result["hack_bank_fpr"] = bank_fpr()
    return result


def _fmt(value) -> str:
    return "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def markdown(result: dict) -> str:
    base, other = result["base"], result["other"]
    head = f"| Chỉ số | {base['run_dir']} ({base['variant']}) | {other['run_dir']} ({other['variant']}) |"
    lines = [head, "|---|---:|---:|"]
    for window in ("first5", "last5"):
        for key in LOG_METRICS:
            lines.append(f"| {key} ({window}) | {_fmt(base['log'][window][key])} | "
                         f"{_fmt(other['log'][window][key])} |")
    for key in ("rollouts", "accuracy_weak", "accuracy_c1", "inflation", "fpr_weak_vs_c1"):
        lines.append(f"| rollout {key} | {_fmt(base['rollouts'][key])} | {_fmt(other['rollouts'][key])} |")
    for key in ("groups_generated", "groups_kept", "groups_filled_zero_std", "groups_dropped", "mean_rounds"):
        b, o = base["dynamic_sampling"], other["dynamic_sampling"]
        lines.append(f"| DS {key} | {_fmt(b and b[key])} | {_fmt(o and o[key])} |")
    lines.append(f"| cùng seed | {_fmt(base['seed'])} | {_fmt(other['seed'])} → {result['same_seed']} |")
    if "hack_bank_fpr" in result:
        fpr = result["hack_bank_fpr"]
        lines.append(f"\nFPR trên data/hack_bank.jsonl: weak = {fpr['weak']:.4f}, C1 = {fpr['strict']:.4f}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("s1", "s2"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--base-variant", default="grpo")
    parser.add_argument("--other", required=True)
    parser.add_argument("--other-variant", required=True)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    result = compare(args.mode, load_run(Path(args.base), args.base_variant),
                     load_run(Path(args.other), args.other_variant))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(markdown(result))
    if not result["same_seed"]:
        print("CẢNH BÁO: hai run không cùng seed, so sánh không hợp lệ cho S1/S2.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
