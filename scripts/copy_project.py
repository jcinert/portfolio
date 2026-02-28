"""
Project Copier for portfolio creation.

Copies source files from the Experiments repo into the portfolio,
applying exclusion rules to skip virtual environments, caches, secrets,
model binaries, and meta-files.

Supports multiple source paths for consolidation (e.g., merging multiple
source folders into one target).

Usage:
    # As CLI
    python copy_project.py /path/to/source /path/to/target
    python copy_project.py /src1 /src2 /path/to/target --sources 2

    # As importable module
    from copy_project import copy_project, copy_multiple_sources
    result = copy_project("/path/to/source", "/path/to/target")
    result = copy_multiple_sources(["/src1", "/src2"], "/path/to/target")
"""

import argparse
import fnmatch
import logging
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Directory names to exclude (exact match, case-sensitive)
EXCLUDED_DIRS: set[str] = {
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "vector_db",
    ".ipynb_aml_checkpoints",
    ".git",
}

# File names to exclude (exact match, case-sensitive)
EXCLUDED_FILES: set[str] = {
    ".env",
    "ssl_workaround.py",
}

# File glob patterns to exclude
EXCLUDED_GLOBS: list[str] = [
    "*.h5",
    "*.zip",
    "*.pyc",
    "*.amltmp",
    "*.amltemp",
]

# Meta-file patterns — files related to interview/assessment process
META_FILE_PATTERNS: list[str] = [
    "*interview*",
    "*assessment*",
    "*assesment*",
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CopyResult:
    """Result of a project copy operation."""

    files_copied: int = 0
    dirs_created: int = 0
    files_skipped: list[str] = field(default_factory=list)
    dirs_skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def should_exclude_dir(name: str) -> bool:
    """Check if a directory name should be excluded."""
    if name in EXCLUDED_DIRS:
        return True
    # Check meta-file patterns against directory names
    name_lower = name.lower()
    for pattern in META_FILE_PATTERNS:
        if fnmatch.fnmatch(name_lower, pattern):
            return True
    return False


def should_exclude_file(name: str) -> bool:
    """Check if a file name should be excluded."""
    if name in EXCLUDED_FILES:
        return True
    # Check glob patterns
    for pattern in EXCLUDED_GLOBS:
        if fnmatch.fnmatch(name, pattern):
            return True
    # Check meta-file patterns (case-insensitive)
    name_lower = name.lower()
    for pattern in META_FILE_PATTERNS:
        if fnmatch.fnmatch(name_lower, pattern):
            return True
    return False


def copy_project(
    source: str | Path,
    target: str | Path,
    extra_excludes: list[str] | None = None,
) -> CopyResult:
    """Copy a project from *source* to *target*, applying exclusion filters.

    Args:
        source: Path to the source project directory.
        target: Path to the target directory (will be created if needed).
        extra_excludes: Optional additional file/dir names to exclude.

    Returns:
        A ``CopyResult`` with stats about the operation.
    """
    src = Path(source)
    dst = Path(target)
    result = CopyResult()

    if not src.is_dir():
        logger.warning("Source directory not found, skipping: %s", src)
        result.errors.append(f"Source not found: {src}")
        return result

    extra = set(extra_excludes) if extra_excludes else set()

    _copy_tree(src, dst, extra, result)

    logger.info(
        "Copied %d files, created %d dirs, skipped %d files and %d dirs from %s",
        result.files_copied,
        result.dirs_created,
        len(result.files_skipped),
        len(result.dirs_skipped),
        src,
    )
    return result


def _copy_tree(
    src: Path,
    dst: Path,
    extra_excludes: set[str],
    result: CopyResult,
) -> None:
    """Recursively copy *src* to *dst*, applying exclusion rules."""
    if not dst.exists():
        dst.mkdir(parents=True, exist_ok=True)
        result.dirs_created += 1

    for item in sorted(src.iterdir()):
        if item.name in extra_excludes:
            logger.debug("Skipping (extra exclude): %s", item)
            if item.is_dir():
                result.dirs_skipped.append(str(item))
            else:
                result.files_skipped.append(str(item))
            continue

        if item.is_dir():
            if should_exclude_dir(item.name):
                logger.debug("Skipping excluded dir: %s", item)
                result.dirs_skipped.append(str(item))
                continue
            _copy_tree(item, dst / item.name, extra_excludes, result)
        elif item.is_file():
            if should_exclude_file(item.name):
                logger.debug("Skipping excluded file: %s", item)
                result.files_skipped.append(str(item))
                continue
            try:
                shutil.copy2(item, dst / item.name)
                result.files_copied += 1
                logger.debug("Copied: %s -> %s", item, dst / item.name)
            except PermissionError as exc:
                logger.error("Permission error copying %s: %s", item, exc)
                result.errors.append(f"Permission error: {item}: {exc}")
                result.files_skipped.append(str(item))
            except OSError as exc:
                logger.error("Error copying %s: %s", item, exc)
                result.errors.append(f"OS error: {item}: {exc}")
                result.files_skipped.append(str(item))


def copy_multiple_sources(
    sources: list[str | Path],
    target: str | Path,
    extra_excludes: list[str] | None = None,
) -> CopyResult:
    """Copy and consolidate multiple source directories into one target.

    Files from later sources overwrite earlier ones if names collide.

    Args:
        sources: List of source directory paths.
        target: Path to the target directory.
        extra_excludes: Optional additional file/dir names to exclude.

    Returns:
        A merged ``CopyResult`` with combined stats.
    """
    merged = CopyResult()

    for src in sources:
        r = copy_project(src, target, extra_excludes=extra_excludes)
        merged.files_copied += r.files_copied
        merged.dirs_created += r.dirs_created
        merged.files_skipped.extend(r.files_skipped)
        merged.dirs_skipped.extend(r.dirs_skipped)
        merged.errors.extend(r.errors)

    return merged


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
        description="Copy project files while applying exclusion patterns."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Source path(s) followed by the target path. The last path is the target.",
    )
    parser.add_argument(
        "--sources",
        type=int,
        default=None,
        help="Number of source paths (default: all but the last argument are sources).",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=None,
        help="Additional file/dir names to exclude.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    paths = args.paths
    if len(paths) < 2:
        logger.error("Need at least one source and one target path.")
        return 1

    num_sources = args.sources if args.sources is not None else len(paths) - 1
    if num_sources < 1 or num_sources >= len(paths):
        logger.error("Invalid --sources value: %d", num_sources)
        return 1

    source_paths = paths[:num_sources]
    target_path = paths[num_sources]

    if len(source_paths) == 1:
        result = copy_project(source_paths[0], target_path, extra_excludes=args.exclude)
    else:
        result = copy_multiple_sources(source_paths, target_path, extra_excludes=args.exclude)

    logger.info(
        "Done: %d files copied, %d dirs created, %d skipped, %d errors",
        result.files_copied,
        result.dirs_created,
        len(result.files_skipped) + len(result.dirs_skipped),
        len(result.errors),
    )

    if result.errors:
        logger.warning("Errors:")
        for err in result.errors:
            logger.warning("  %s", err)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
