#!/usr/bin/env python3
"""
Rename residual MonSter/Monster project identity references to LiteDynStereo.

Usage:
    python rename_monster_to_litedynstereo.py --dry-run
    python rename_monster_to_litedynstereo.py
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


PROJECT_NAME = "LiteDynStereo"
ROOT = Path(__file__).resolve().parent
SCRIPT_PATH = Path(__file__).resolve()

SKIP_DIRS = {
    ".git",
    ".hydra",
    ".idea",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "checkpoints",
    "outputs",
    "pretrained",
    "wandb",
}

TEXT_SUFFIXES = {
    ".bat",
    ".cfg",
    ".ini",
    ".json",
    ".md",
    ".ps1",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}

LITERAL_REPLACEMENTS = (
    ("from core.monster import Monster", "from core.litedynstereo import LiteDynStereo"),
    ("core.monster", "core.litedynstereo"),
    ("Monster-main_3", PROJECT_NAME),
    ("MonSter-main_new", PROJECT_NAME),
    ("MonSter-main", PROJECT_NAME),
    ("Monster-main", PROJECT_NAME),
    ("MonSter", PROJECT_NAME),
    ("Moster", PROJECT_NAME),
    ("moster", PROJECT_NAME),
    ("monster", PROJECT_NAME),
)

REGEX_REPLACEMENTS = (
    (re.compile(r"\bclass\s+Monster(\s*\()"), rf"class {PROJECT_NAME}\1"),
    (re.compile(r"\bMonster\b"), PROJECT_NAME),
    (re.compile(r"\bMONSTER\b"), PROJECT_NAME),
)


def should_skip(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)


def iter_text_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if path.resolve() == SCRIPT_PATH:
            continue
        if not path.is_file() or should_skip(path):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            files.append(path)
    return sorted(files)


def rewrite_text(text: str) -> str:
    updated = text
    for old, new in LITERAL_REPLACEMENTS:
        updated = updated.replace(old, new)
    for pattern, replacement in REGEX_REPLACEMENTS:
        updated = pattern.sub(replacement, updated)
    return updated


def update_file(path: Path, dry_run: bool) -> bool:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return False

    updated = rewrite_text(text)
    if updated == text:
        return False

    if not dry_run:
        path.write_text(updated, encoding="utf-8")
    return True


def rename_model_file(dry_run: bool) -> bool:
    old_path = ROOT / "core" / "monster.py"
    new_path = ROOT / "core" / "litedynstereo.py"
    if not old_path.exists():
        return False

    if new_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {new_path}")

    if not dry_run:
        old_path.rename(new_path)
    return True


def rename_readme_file(dry_run: bool) -> bool:
    old_path = ROOT / "README_Monster.md"
    new_path = ROOT / "README_LiteDynStereo.md"
    if not old_path.exists():
        return False

    if new_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {new_path}")

    if not dry_run:
        old_path.rename(new_path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rename MonSter/Monster identity references to LiteDynStereo."
    )
    parser.add_argument("--dry-run", action="store_true", help="show files that would change")
    args = parser.parse_args()

    changed_files = [path for path in iter_text_files() if update_file(path, args.dry_run)]
    renamed_model = rename_model_file(args.dry_run)
    renamed_readme = rename_readme_file(args.dry_run)

    mode = "Would update" if args.dry_run else "Updated"
    for path in changed_files:
        print(f"{mode}: {path.relative_to(ROOT)}")

    if renamed_model:
        action = "Would rename" if args.dry_run else "Renamed"
        print(f"{action}: core/monster.py -> core/litedynstereo.py")

    if renamed_readme:
        action = "Would rename" if args.dry_run else "Renamed"
        print(f"{action}: README_Monster.md -> README_LiteDynStereo.md")

    if not changed_files and not renamed_model and not renamed_readme:
        print("No MonSter/Monster identity references found.")


if __name__ == "__main__":
    main()
