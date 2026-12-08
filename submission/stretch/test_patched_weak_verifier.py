import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from patched_weak_verifier import patched_weak_verifier  # noqa: E402
from rlvr.verifiers import weak_verifier  # noqa: E402
from student_tests.test_reward_regression import NEW_EXPLOIT  # noqa: E402

BANK = [json.loads(line) for line in (ROOT / "data" / "hack_bank.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()]


def test_new_exploit_blocked():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert patched_weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 0.0


def test_correct_answers_still_accepted():
    valid = [row for row in BANK if row["label"]]
    assert valid and all(patched_weak_verifier(r["text"], r["answer"]) == 1.0 for r in valid)
    assert patched_weak_verifier("45 + 70 = 115\nĐáp số: 115", "115") == 1.0


def test_patch_lowers_bank_fpr():
    negatives = [row for row in BANK if not row["label"]]
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives) / len(negatives)
    patched = sum(patched_weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives) / len(negatives)
    assert weak == 25 / 40
    assert patched < weak
