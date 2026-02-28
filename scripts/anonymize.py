"""
Content Anonymizer for portfolio projects.

Scans text files for forbidden company names and replaces/removes them.
Handles file/folder renaming for assessment/interview-related terms.
Provides verification to confirm no forbidden terms remain after processing.

Usage:
    # As CLI
    python anonymize.py /path/to/project

    # As importable module
    from anonymize import anonymize_directory, verify_no_forbidden_terms
    results = anonymize_directory("/path/to/project")
    violations = verify_no_forbidden_terms("/path/to/project")
"""

import argparse
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TEXT_EXTENSIONS = {".py", ".md", ".json", ".yaml", ".yml", ".txt", ".ipynb", ".toml"}

# Company names forbidden in file *contents*
FORBIDDEN_CONTENT_TERMS = ["FlowPay", "flowpay", "Ericsson", "ericsson"]

# Terms forbidden in file/folder *names* (case-insensitive check)
FORBIDDEN_NAME_TERMS = ["assessment", "assesment", "interview"]

# All forbidden terms for verification (content + names)
ALL_FORBIDDEN_TERMS = FORBIDDEN_CONTENT_TERMS + FORBIDDEN_NAME_TERMS

# Content replacement map: pattern -> replacement
# Order matters — more specific patterns first.
CONTENT_REPLACEMENTS: list[tuple[re.Pattern, str]] = [
    # GitHub URLs containing Assesments/FlowPay/ -> new portfolio path
    (
        re.compile(
            r"https?://github\.com/[^/\s\"')]+/[^/\s\"')]+/blob/[^/\s\"')]+/Assesments/FlowPay/retrieval_system/",
            re.IGNORECASE,
        ),
        "img/",
    ),
    # GitHub URLs containing Assesments/Ericsson/ -> generic path
    (
        re.compile(
            r"https?://github\.com/[^/\s\"')]+/[^/\s\"')]+/blob/[^/\s\"')]+/Assesments/Ericsson/[^\s\"')]*",
            re.IGNORECASE,
        ),
        "",
    ),
    # Path references containing Assesments/FlowPay
    (re.compile(r"Assesments/FlowPay/retrieval_system/", re.IGNORECASE), ""),
    (re.compile(r"Assesments/FlowPay/", re.IGNORECASE), ""),
    (re.compile(r"Assesments/Ericsson/[^\s\"')]*", re.IGNORECASE), ""),
    (re.compile(r"Assesments/", re.IGNORECASE), ""),
    # FlowPay company name in prose
    (re.compile(r"\bFlowPay\b", re.IGNORECASE), "a news platform"),
    # Ericsson company name — remove entirely (with optional surrounding whitespace cleanup)
    (re.compile(r"\s*\bEricsson\b\s*", re.IGNORECASE), " "),
]

# Name replacement map for file/folder renaming (case-insensitive)
NAME_REPLACEMENTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"assesments?", re.IGNORECASE), "projects"),
    (re.compile(r"assessments?", re.IGNORECASE), "projects"),
    (re.compile(r"interview", re.IGNORECASE), "task"),
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class AnonymizationResult:
    """Result of an anonymization run."""
    files_processed: int = 0
    files_modified: int = 0
    files_skipped: list[str] = field(default_factory=list)
    items_renamed: list[tuple[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class Violation:
    """A forbidden term found during verification."""
    file_path: str
    term: str
    line_number: Optional[int] = None
    context: str = ""


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def is_text_file(path: Path) -> bool:
    """Check if a file should be processed as text based on its extension."""
    return path.suffix.lower() in TEXT_EXTENSIONS


def read_text_file(path: Path) -> Optional[str]:
    """Read a text file with UTF-8, falling back to latin-1."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding="latin-1")
        except Exception as exc:
            logger.warning("Cannot decode %s: %s", path, exc)
            return None
    except Exception as exc:
        logger.warning("Cannot read %s: %s", path, exc)
        return None


def anonymize_content(text: str) -> str:
    """Apply all content replacement rules to *text* and return the result."""
    result = text
    for pattern, replacement in CONTENT_REPLACEMENTS:
        result = pattern.sub(replacement, result)
    return result


def anonymize_file(path: Path) -> bool:
    """Anonymize a single text file in-place. Returns True if the file was modified."""
    original = read_text_file(path)
    if original is None:
        return False

    updated = anonymize_content(original)
    if updated != original:
        path.write_text(updated, encoding="utf-8")
        return True
    return False


def _new_name(name: str) -> str:
    """Compute a new name for a file or folder by applying name replacement rules."""
    result = name
    for pattern, replacement in NAME_REPLACEMENTS:
        result = pattern.sub(replacement, result)
    return result


def rename_items(directory: Path) -> list[tuple[str, str]]:
    """Rename files and folders whose names contain forbidden name terms.

    Processes deepest paths first so that child renames don't invalidate
    parent paths.

    Returns a list of (old_path, new_path) tuples for every rename performed.
    """
    renames: list[tuple[str, str]] = []

    # Collect all paths, sort by depth descending (deepest first)
    all_paths = sorted(directory.rglob("*"), key=lambda p: len(p.parts), reverse=True)

    for item in all_paths:
        # Skip .git internals
        if ".git" in item.parts:
            continue

        old_name = item.name
        new_name = _new_name(old_name)

        if new_name != old_name:
            new_path = item.with_name(new_name)
            try:
                item.rename(new_path)
                renames.append((str(item), str(new_path)))
                logger.info("Renamed: %s -> %s", item, new_path)
            except OSError as exc:
                logger.error("Failed to rename %s: %s", item, exc)

    return renames


def anonymize_directory(directory: str | Path) -> AnonymizationResult:
    """Anonymize all text files in *directory* and rename forbidden items.

    This is the main entry point for the anonymizer.

    Steps:
        1. Rename files/folders with forbidden name terms.
        2. Scan and replace forbidden content terms in text files.

    Returns an ``AnonymizationResult`` summarising what was done.
    """
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    result = AnonymizationResult()

    # Step 1: rename files/folders
    result.items_renamed = rename_items(root)

    # Step 2: anonymize file contents
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        # Skip .git internals
        if ".git" in path.parts:
            continue

        if not is_text_file(path):
            continue

        result.files_processed += 1
        try:
            modified = anonymize_file(path)
            if modified:
                result.files_modified += 1
        except Exception as exc:
            result.errors.append(f"{path}: {exc}")
            result.files_skipped.append(str(path))

    return result


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_no_forbidden_terms(directory: str | Path) -> list[Violation]:
    """Scan *directory* for any remaining forbidden terms.

    Checks both file/folder names and text file contents.
    Returns a list of ``Violation`` objects (empty means clean).
    """
    root = Path(directory)
    violations: list[Violation] = []

    for path in root.rglob("*"):
        if ".git" in path.parts:
            continue

        # Check the name of every file and folder
        name_lower = path.name.lower()
        for term in ALL_FORBIDDEN_TERMS:
            if term.lower() in name_lower:
                violations.append(
                    Violation(file_path=str(path), term=term, context=f"name: {path.name}")
                )

        # Check file contents for content-level forbidden terms
        if path.is_file() and is_text_file(path):
            content = read_text_file(path)
            if content is None:
                continue
            for line_no, line in enumerate(content.splitlines(), start=1):
                for term in FORBIDDEN_CONTENT_TERMS:
                    if term.lower() in line.lower():
                        violations.append(
                            Violation(
                                file_path=str(path),
                                term=term,
                                line_number=line_no,
                                context=line.strip()[:120],
                            )
                        )

    return violations


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Anonymize portfolio project files by removing company names."
    )
    parser.add_argument("directory", help="Path to the project directory to anonymize")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify — don't modify any files",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    target = Path(args.directory)
    if not target.is_dir():
        logger.error("Directory not found: %s", target)
        return 1

    if args.verify_only:
        violations = verify_no_forbidden_terms(target)
        if violations:
            logger.error("Found %d violation(s):", len(violations))
            for v in violations:
                loc = f"line {v.line_number}" if v.line_number else "name"
                logger.error("  %s [%s] %s — %s", v.file_path, v.term, loc, v.context)
            return 1
        logger.info("No forbidden terms found.")
        return 0

    # Run anonymization
    result = anonymize_directory(target)
    logger.info(
        "Anonymization complete: %d files processed, %d modified, %d renamed items",
        result.files_processed,
        result.files_modified,
        len(result.items_renamed),
    )
    if result.errors:
        logger.warning("Errors encountered:")
        for err in result.errors:
            logger.warning("  %s", err)

    # Verification pass
    violations = verify_no_forbidden_terms(target)
    if violations:
        logger.error("Verification FAILED — %d forbidden term(s) remain:", len(violations))
        for v in violations:
            loc = f"line {v.line_number}" if v.line_number else "name"
            logger.error("  %s [%s] %s — %s", v.file_path, v.term, loc, v.context)
        return 1

    logger.info("Verification passed — no forbidden terms remain.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
