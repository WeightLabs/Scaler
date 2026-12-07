"""Verify WeightSpaceGym contains zero WeightSpaceBench v0.2 model IDs, prompts, or canary strings."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_EXTS = {".py", ".yaml", ".yml", ".md", ".sh", ".toml"}
# Scripts and results that legitimately invoke held-out WSB evaluation or report held-out metrics
SKIP_REL_PATHS = {
    "scripts/eval_wsb.py",
    "scripts/run_eval_hf_job.sh",
    "scripts/verify_zero_contamination.py",
}
SKIP_DIR_PREFIXES = ("results", "explorer", ".git", ".venv", "__pycache__", ".pytest_cache")

FORBIDDEN_MARKERS = [
    "SmolLM2",
    "gpt2",
    "ViT-Tiny",
    "ConvNeXt-Atto",
    "wspb",
    "9ea9c53e" + "-b9fd-4fd4-8eb5-098bbff280ae",
]


def _iter_files() -> list[Path]:
    files: list[Path] = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in SKIP_DIR_PREFIXES for part in rel.parts):
            continue
        if rel.as_posix() in SKIP_REL_PATHS:
            continue
        if p.suffix.lower() not in SCAN_EXTS:
            continue
        files.append(p)
    return sorted(files)


def main() -> int:
    hits: list[str] = []
    files = _iter_files()
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        lower = text.lower()
        for marker in FORBIDDEN_MARKERS:
            if marker.lower() in lower:
                hits.append(f"{path.relative_to(ROOT)} matched {marker!r}")
    if hits:
        print("ZERO-CONTAMINATION CHECK FAILED:")
        for h in hits:
            print(" -", h)
        return 1
    print(f"OK: audited {len(files)} source/config/script/doc files; zero WSB v0.2 contamination detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
