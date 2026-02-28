"""
Portfolio Validation Script.

Implements all 11 correctness properties from the design document as
automated checks against a completed portfolio repository.

Usage:
    # As CLI
    python validate_portfolio.py --portfolio-path ./portfolio --source-path ./Experiments

    # As importable module
    from validate_portfolio import validate_portfolio, ValidationResult
    results = validate_portfolio("/path/to/portfolio", "/path/to/source")
"""

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KEBAB_CASE_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

VALID_CATEGORIES = {"llm", "nlp", "time-series", "data-analysis"}

EXPECTED_PROJECTS = [
    "llm/rag-chat-local-files",
    "llm/rag-chat-website",
    "llm/semantic-news-retrieval",
    "llm/edtech-ai",
    "nlp/topic-modeling-tweets",
    "time-series/bitcoin-price-prediction",
    "time-series/prophet-forecasting",
    "time-series/synthetic-time-series",
    "data-analysis/process-mining",
]

README_REQUIRED_SECTIONS = ["Tech Stack", "How to Run", "Project Structure"]

EXCLUDED_NAMES = {
    ".venv", "__pycache__", ".env", "vector_db",
    "ssl_workaround.py", ".ipynb_aml_checkpoints",
    "CondaEnv", "HackerRanks", "OpenChat", "ComputerVision",
}

EXCLUDED_GLOBS = ["*.h5", "*.pyc", "*.amltmp", "*.amltemp", "*.zip"]

# Streamlit is excluded only as a top-level folder
EXCLUDED_TOP_LEVEL = {"Streamlit"}

GITIGNORE_REQUIRED_PATTERNS = [
    ".venv/", "__pycache__/", "*.pyc", ".env",
    "vector_db/", "*.h5", ".vscode/", ".idea/",
    ".amltmp", ".amltemp", ".ipynb_aml_checkpoints/",
]

FORBIDDEN_CONTENT_TERMS = ["flowpay", "ericsson"]
FORBIDDEN_NAME_TERMS = ["assessment", "assesment", "interview"]

TEXT_EXTENSIONS = {".py", ".md", ".json", ".yaml", ".yml", ".txt", ".ipynb", ".toml"}

# Top-level items that are not category directories
ROOT_NON_CATEGORY = {".git", ".gitignore", "README.md", "scripts"}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    """Result of a single validation check."""
    name: str
    passed: bool
    details: list[str] = field(default_factory=list)


@dataclass
class ValidationResult:
    """Aggregated result of all validation checks."""
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def summary(self) -> str:
        passed = sum(1 for c in self.checks if c.passed)
        total = len(self.checks)
        return f"{passed}/{total} checks passed"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _iter_dirs(root: Path) -> list[Path]:
    """Yield all directories under *root*, excluding .git/."""
    dirs = []
    for dirpath, dirnames, _ in os.walk(root):
        # Skip .git subtree
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for d in dirnames:
            dirs.append(Path(dirpath) / d)
    return dirs


def _iter_all_items(root: Path) -> list[Path]:
    """Yield all files and directories under *root*, excluding .git/."""
    items = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        p = Path(dirpath)
        for d in dirnames:
            items.append(p / d)
        for f in filenames:
            items.append(p / f)
    return items


def _get_project_dirs(root: Path) -> list[Path]:
    """Return project directories (one level below category dirs)."""
    projects = []
    for cat in VALID_CATEGORIES:
        cat_dir = root / cat
        if cat_dir.is_dir():
            for item in sorted(cat_dir.iterdir()):
                if item.is_dir():
                    projects.append(item)
    return projects


def _matches_glob(name: str, patterns: list[str]) -> bool:
    """Check if *name* matches any of the glob patterns."""
    import fnmatch
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def _read_text(path: Path) -> str | None:
    """Read a text file with UTF-8, falling back to latin-1."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding="latin-1")
        except Exception:
            return None
    except Exception:
        return None


def _hash_file_tree(root: Path) -> str:
    """Compute a SHA-256 hash of the file tree under *root* (excluding .git/).

    Hashes the sorted list of relative paths and their contents.
    """
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        rel_dir = Path(dirpath).relative_to(root)
        for fname in sorted(filenames):
            rel_path = str(rel_dir / fname)
            h.update(rel_path.encode("utf-8"))
            fpath = Path(dirpath) / fname
            try:
                h.update(fpath.read_bytes())
            except (OSError, PermissionError):
                h.update(b"<unreadable>")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Property checks
# ---------------------------------------------------------------------------

def check_kebab_case_naming(root: Path) -> CheckResult:
    """Property 1: All category and project directory names must be lowercase kebab-case.

    Per Requirement 2.6, this applies to category folders and project folders
    (top two levels). Internal project subdirectories are not required to be
    kebab-case as they may follow the conventions of the original source code.
    """
    result = CheckResult(name="Property 1: Kebab-case folder naming", passed=True)
    for d in _iter_dirs(root):
        rel = d.relative_to(root)
        # Only check category dirs (depth 1) and project dirs (depth 2)
        # Skip scripts/ and other non-category top-level dirs
        if rel.parts[0] in ROOT_NON_CATEGORY:
            continue
        depth = len(rel.parts)
        if depth > 2:
            continue
        name = d.name
        if not KEBAB_CASE_RE.match(name):
            result.passed = False
            result.details.append(f"Non-kebab-case directory: {rel}")
    return result


def check_readme_completeness(root: Path) -> CheckResult:
    """Property 2: Every project folder has a complete README.md."""
    result = CheckResult(name="Property 2: Project README completeness", passed=True)
    projects = _get_project_dirs(root)

    if not projects:
        result.passed = False
        result.details.append("No project directories found")
        return result

    for proj in projects:
        readme = proj / "README.md"
        if not readme.is_file():
            result.passed = False
            result.details.append(f"Missing README.md: {proj.relative_to(root)}")
            continue

        content = _read_text(readme)
        if content is None:
            result.passed = False
            result.details.append(f"Cannot read README.md: {proj.relative_to(root)}")
            continue

        # Check for H1 title
        if not re.search(r"^# .+", content, re.MULTILINE):
            result.passed = False
            result.details.append(
                f"Missing H1 title in README: {proj.relative_to(root)}"
            )

        # Check for description (H2 Description or a paragraph after H1)
        has_description = (
            re.search(r"^##\s+Description", content, re.MULTILINE | re.IGNORECASE)
            or re.search(r"^# .+\n\n.{20,}", content, re.MULTILINE)
        )
        if not has_description:
            result.passed = False
            result.details.append(
                f"Missing Description section in README: {proj.relative_to(root)}"
            )

        for section in README_REQUIRED_SECTIONS:
            if not re.search(
                rf"^##\s+{re.escape(section)}", content, re.MULTILINE | re.IGNORECASE
            ):
                result.passed = False
                result.details.append(
                    f"Missing '{section}' section in README: {proj.relative_to(root)}"
                )

    return result


def check_dependency_file(root: Path) -> CheckResult:
    """Property 3: Every project folder has a pyproject.toml."""
    result = CheckResult(name="Property 3: Dependency file presence", passed=True)
    projects = _get_project_dirs(root)

    if not projects:
        result.passed = False
        result.details.append("No project directories found")
        return result

    for proj in projects:
        if not (proj / "pyproject.toml").is_file():
            result.passed = False
            result.details.append(
                f"Missing pyproject.toml: {proj.relative_to(root)}"
            )
    return result


def check_notebook_markdown(root: Path) -> CheckResult:
    """Property 4: Every .ipynb has at least one markdown cell with a header."""
    result = CheckResult(name="Property 4: Notebook markdown quality", passed=True)

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for fname in filenames:
            if not fname.endswith(".ipynb"):
                continue
            fpath = Path(dirpath) / fname
            content = _read_text(fpath)
            if content is None:
                result.passed = False
                result.details.append(f"Cannot read notebook: {fpath.relative_to(root)}")
                continue

            try:
                nb = json.loads(content)
            except json.JSONDecodeError:
                result.passed = False
                result.details.append(
                    f"Invalid JSON in notebook: {fpath.relative_to(root)}"
                )
                continue

            cells = nb.get("cells", [])
            has_md_header = False
            for cell in cells:
                if cell.get("cell_type") == "markdown":
                    source = "".join(cell.get("source", []))
                    if re.search(r"^#\s", source, re.MULTILINE):
                        has_md_header = True
                        break

            if not has_md_header:
                result.passed = False
                result.details.append(
                    f"No markdown header in notebook: {fpath.relative_to(root)}"
                )

    return result


def check_no_excluded_files(root: Path) -> CheckResult:
    """Property 5: No excluded files or folders exist in the portfolio."""
    result = CheckResult(name="Property 5: No excluded files or folders", passed=True)

    for item in _iter_all_items(root):
        name = item.name
        rel = item.relative_to(root)

        # Skip the scripts directory — it's tooling, not portfolio content
        rel_parts = rel.parts
        if rel_parts and rel_parts[0] == "scripts":
            continue

        # Check exact-match excluded names
        if name in EXCLUDED_NAMES:
            result.passed = False
            result.details.append(f"Excluded item found: {rel}")
            continue

        # Check glob patterns
        if _matches_glob(name, EXCLUDED_GLOBS):
            result.passed = False
            result.details.append(f"Excluded pattern match: {rel}")
            continue

        # Streamlit only excluded as top-level folder
        if item.is_dir() and name == "Streamlit" and item.parent == root:
            result.passed = False
            result.details.append(f"Excluded top-level folder: {rel}")

    return result


def check_gitignore_completeness(root: Path) -> CheckResult:
    """Property 6: Root .gitignore covers all required patterns."""
    result = CheckResult(name="Property 6: Gitignore completeness", passed=True)
    gitignore_path = root / ".gitignore"

    if not gitignore_path.is_file():
        result.passed = False
        result.details.append("Missing root .gitignore")
        return result

    content = _read_text(gitignore_path)
    if content is None:
        result.passed = False
        result.details.append("Cannot read .gitignore")
        return result

    # Parse non-comment, non-empty lines
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    for pattern in GITIGNORE_REQUIRED_PATTERNS:
        # Check if the pattern (or a covering variant) is present
        # e.g., ".venv/" covers ".venv", "*.pyc" covers "*.pyc"
        found = False
        pattern_bare = pattern.rstrip("/")
        for line in lines:
            line_bare = line.rstrip("/")
            if line_bare == pattern_bare or line == pattern:
                found = True
                break
        if not found:
            result.passed = False
            result.details.append(f"Missing gitignore pattern: {pattern}")

    return result


def check_root_readme_coverage(root: Path) -> CheckResult:
    """Property 7: Root README references every project folder."""
    result = CheckResult(name="Property 7: Root README project coverage", passed=True)
    readme_path = root / "README.md"

    if not readme_path.is_file():
        result.passed = False
        result.details.append("Missing root README.md")
        return result

    content = _read_text(readme_path)
    if content is None:
        result.passed = False
        result.details.append("Cannot read root README.md")
        return result

    content_lower = content.lower()
    projects = _get_project_dirs(root)

    for proj in projects:
        proj_name = proj.name
        if proj_name.lower() not in content_lower:
            result.passed = False
            result.details.append(f"Project not referenced in root README: {proj_name}")

    return result


def check_branch_naming(root: Path) -> CheckResult:
    """Property 8: Git branches follow project/<name> convention."""
    result = CheckResult(name="Property 8: Branch naming convention", passed=True)

    git_dir = root / ".git"
    if not git_dir.is_dir():
        result.details.append("Not a Git repository — skipping branch check")
        return result

    # Collect branch names from refs/heads
    refs_dir = git_dir / "refs" / "heads"
    branches: list[str] = []

    if refs_dir.is_dir():
        for dirpath, _, filenames in os.walk(refs_dir):
            for fname in filenames:
                ref_path = Path(dirpath) / fname
                rel = ref_path.relative_to(refs_dir)
                branches.append(str(rel).replace(os.sep, "/"))

    # Also check packed-refs
    packed_refs = git_dir / "packed-refs"
    if packed_refs.is_file():
        content = _read_text(packed_refs)
        if content:
            for line in content.splitlines():
                line = line.strip()
                if line.startswith("#") or not line:
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    ref = parts[1]
                    if ref.startswith("refs/heads/"):
                        branches.append(ref[len("refs/heads/"):])

    # Get expected project folder names
    project_names = {p.name for p in _get_project_dirs(root)}

    # Check that project/* branches match project folder names
    project_branches = [b for b in branches if b.startswith("project/")]
    for branch in project_branches:
        proj_name = branch[len("project/"):]
        if proj_name not in project_names:
            result.passed = False
            result.details.append(
                f"Branch '{branch}' does not match any project folder"
            )

    return result


def check_source_preservation(
    portfolio_root: Path, source_root: Path | None
) -> CheckResult:
    """Property 9: Source repo file tree hash is unchanged.

    This check requires both a before-hash (stored) and the current source path.
    If no source path is provided, the check is skipped with a note.
    """
    result = CheckResult(name="Property 9: Source repo preservation", passed=True)

    if source_root is None or not source_root.is_dir():
        result.details.append(
            "Source path not provided or not found — skipping preservation check"
        )
        return result

    # Look for a stored hash file in the portfolio scripts directory
    hash_file = portfolio_root / "scripts" / ".source_hash"
    if hash_file.is_file():
        stored_hash = hash_file.read_text().strip()
        current_hash = _hash_file_tree(source_root)
        if stored_hash != current_hash:
            result.passed = False
            result.details.append(
                f"Source repo hash mismatch: stored={stored_hash[:16]}… "
                f"current={current_hash[:16]}…"
            )
    else:
        # No stored hash — compute and store for future runs
        current_hash = _hash_file_tree(source_root)
        try:
            hash_file.parent.mkdir(parents=True, exist_ok=True)
            hash_file.write_text(current_hash)
            result.details.append(
                f"No stored hash found. Computed and saved: {current_hash[:16]}…"
            )
        except OSError as exc:
            result.details.append(f"Could not save hash file: {exc}")

    return result


def check_no_forbidden_terms(root: Path) -> CheckResult:
    """Property 10: No forbidden company/assessment terms in the portfolio."""
    result = CheckResult(name="Property 10: No forbidden terms", passed=True)

    for item in _iter_all_items(root):
        rel = item.relative_to(root)

        # Skip the scripts directory — it legitimately contains forbidden terms
        # as constants for the validation/anonymization logic itself.
        rel_parts = rel.parts
        if rel_parts and rel_parts[0] == "scripts":
            continue

        # Check file/folder names for name-level forbidden terms
        name_lower = item.name.lower()
        for term in FORBIDDEN_NAME_TERMS:
            if term in name_lower:
                result.passed = False
                result.details.append(
                    f"Forbidden name term '{term}' in: {rel}"
                )

        # Check file paths and content for content-level forbidden terms
        path_str_lower = str(rel).lower()
        for term in FORBIDDEN_CONTENT_TERMS:
            if term in path_str_lower:
                result.passed = False
                result.details.append(
                    f"Forbidden content term '{term}' in path: {rel}"
                )

        # Check file contents
        if item.is_file() and item.suffix.lower() in TEXT_EXTENSIONS:
            content = _read_text(item)
            if content is None:
                continue
            content_lower = content.lower()
            for term in FORBIDDEN_CONTENT_TERMS:
                if term in content_lower:
                    # Find first occurrence for context
                    for line_no, line in enumerate(content.splitlines(), 1):
                        if term in line.lower():
                            result.passed = False
                            result.details.append(
                                f"Forbidden term '{term}' in {rel}:{line_no} — "
                                f"{line.strip()[:80]}"
                            )
                            break

    return result



def check_category_structure(root: Path) -> CheckResult:
    """Property 11: Top-level directories are valid categories only."""
    result = CheckResult(name="Property 11: Category structure", passed=True)

    for item in sorted(root.iterdir()):
        if not item.is_dir():
            continue
        name = item.name
        if name in ROOT_NON_CATEGORY:
            continue
        if name not in VALID_CATEGORIES:
            result.passed = False
            result.details.append(f"Invalid top-level directory: {name}")

    return result


# ---------------------------------------------------------------------------
# Main validation orchestrator
# ---------------------------------------------------------------------------

def validate_portfolio(
    portfolio_path: str | Path,
    source_path: str | Path | None = None,
) -> ValidationResult:
    """Run all 11 correctness property checks against the portfolio.

    Args:
        portfolio_path: Path to the portfolio repository root.
        source_path: Optional path to the source (Experiments) repository
                     for the preservation check.

    Returns:
        A ``ValidationResult`` containing all check results.
    """
    root = Path(portfolio_path)
    source = Path(source_path) if source_path else None
    result = ValidationResult()

    result.checks.append(check_kebab_case_naming(root))
    result.checks.append(check_readme_completeness(root))
    result.checks.append(check_dependency_file(root))
    result.checks.append(check_notebook_markdown(root))
    result.checks.append(check_no_excluded_files(root))
    result.checks.append(check_gitignore_completeness(root))
    result.checks.append(check_root_readme_coverage(root))
    result.checks.append(check_branch_naming(root))
    result.checks.append(check_source_preservation(root, source))
    result.checks.append(check_no_forbidden_terms(root))
    result.checks.append(check_category_structure(root))

    return result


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
        description="Validate the portfolio against all 11 correctness properties."
    )
    parser.add_argument(
        "--portfolio-path",
        required=True,
        help="Path to the portfolio repository root.",
    )
    parser.add_argument(
        "--source-path",
        default=None,
        help="Path to the source (Experiments) repository for preservation check.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    portfolio = Path(args.portfolio_path)
    if not portfolio.is_dir():
        logger.error("Portfolio path not found: %s", portfolio)
        return 1

    source = Path(args.source_path) if args.source_path else None
    if source and not source.is_dir():
        logger.warning("Source path not found: %s — skipping preservation check", source)
        source = None

    result = validate_portfolio(portfolio, source)

    # Print results
    for check in result.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}")
        for detail in check.details:
            print(f"       {detail}")

    print()
    print(result.summary)

    return 0 if result.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
