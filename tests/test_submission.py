"""Contract tests for the submission package itself (repo schema, word limit, pinning)."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_required_files_exist():
    for f in ("README.md", "SUBMISSION.md", "Dockerfile", "Makefile", "src", "tests", "requirements-dev.lock"):
        assert (ROOT / f).exists(), f


def test_submission_md_within_800_words_and_has_all_sections():
    txt = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    words = len(re.findall(r"\S+", txt))
    assert words <= 800, f"SUBMISSION.md has {words} words"
    for h in ("1. Problem Definition", "2. Solution Approach", "3. User Interface", "4. System Architecture",
              "5. Invariants", "6. Empirical Benchmarks", "7. Trade-Off", "8. AI Assistance Audit Log"):
        assert h in txt, h


def test_dev_lock_is_fully_pinned():
    for line in (ROOT / "requirements-dev.lock").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[0-9][\w.\-]*", line), line


def test_runtime_has_no_third_party_imports():
    allowed = {"__future__", "math", "random", "time", "heapq", "hashlib", "os", "json", "argparse", "sys", "html",
               "statistics", "dataclasses", "typing", "collections", "enum", "concurrent"}
    for p in (ROOT / "src").rglob("*.py"):
        for m in re.finditer(r"^\s*(?:from|import)\s+([A-Za-z_][\w]*)", p.read_text(encoding="utf-8"), re.M):
            assert m.group(1) in allowed or m.group(1) == "yubi_mm", (p.name, m.group(1))
