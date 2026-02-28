"""
Project README Template Generator for portfolio projects.

Produces standardized README.md files with consistent sections:
title, description, tech stack, how to run, and project structure.

Auto-generates the project structure tree from the actual directory.

Usage:
    # As CLI
    python generate_readme.py /path/to/project --title "My Project" --description "What it does"
    python generate_readme.py /path/to/project --title "My Project" --description "Desc" --tech "Python" "FastAPI"

    # As importable module
    from generate_readme import generate_readme, write_readme
    content = generate_readme(
        title="My Project",
        description="What it does.",
        tech_stack=["Python", "FastAPI"],
        project_dir="/path/to/project",
    )
    write_readme("/path/to/project", content)
"""

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Directories to skip when building the project structure tree
TREE_SKIP_DIRS: set[str] = {
    ".venv", "venv", "env", "__pycache__", ".git",
    "vector_db", ".ipynb_aml_checkpoints", "node_modules",
}

# Files to skip in the tree
TREE_SKIP_FILES: set[str] = {
    ".DS_Store", "Thumbs.db",
}

# Default run commands using uv
DEFAULT_RUN_COMMANDS: list[str] = [
    "git clone <repository-url>",
    "cd <project-folder>",
    "uv sync",
    "uv run <entry-point>",
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ProjectMetadata:
    """Metadata describing a portfolio project."""

    title: str
    description: str
    tech_stack: list[str] = field(default_factory=list)
    run_commands: list[str] = field(default_factory=list)
    project_dir: str | Path | None = None


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def build_tree(directory: str | Path, prefix: str = "", max_depth: int = 3) -> str:
    """Build an ASCII tree representation of *directory*.

    Args:
        directory: Root directory to scan.
        prefix: Current line prefix (used for recursion).
        max_depth: Maximum depth to recurse into.

    Returns:
        A multi-line string showing the directory tree.
    """
    root = Path(directory)
    if not root.is_dir():
        return ""

    lines: list[str] = []
    if not prefix:
        lines.append(".")

    _build_tree_recursive(root, prefix, lines, current_depth=0, max_depth=max_depth)
    return "\n".join(lines)


def _build_tree_recursive(
    directory: Path,
    prefix: str,
    lines: list[str],
    current_depth: int,
    max_depth: int,
) -> None:
    """Recursively build tree lines for *directory*."""
    if current_depth >= max_depth:
        return

    items = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))

    # Filter out skipped items
    filtered: list[Path] = []
    for item in items:
        if item.is_dir() and item.name in TREE_SKIP_DIRS:
            continue
        if item.is_file() and item.name in TREE_SKIP_FILES:
            continue
        filtered.append(item)

    for i, item in enumerate(filtered):
        is_last = i == len(filtered) - 1
        connector = "└── " if is_last else "├── "
        lines.append(f"{prefix}{connector}{item.name}")

        if item.is_dir():
            extension = "    " if is_last else "│   "
            _build_tree_recursive(
                item,
                prefix + extension,
                lines,
                current_depth + 1,
                max_depth,
            )


def generate_readme(
    title: str,
    description: str,
    tech_stack: list[str] | None = None,
    run_commands: list[str] | None = None,
    project_dir: str | Path | None = None,
) -> str:
    """Generate a standardized README.md content string.

    Args:
        title: Project title (used as H1 heading).
        description: Project description (what it does, approach used).
        tech_stack: List of key technologies/frameworks.
        run_commands: Step-by-step commands to run the project.
            Defaults to generic uv sync/run instructions.
        project_dir: Path to the project directory for auto-generating
            the project structure tree. If None, a placeholder is used.

    Returns:
        A formatted README.md content string.
    """
    tech = tech_stack or []
    commands = run_commands or DEFAULT_RUN_COMMANDS

    sections: list[str] = []

    # 1. Title
    sections.append(f"# {title}")

    # 2. Description
    sections.append("## Description")
    sections.append(description)

    # 3. Tech Stack
    sections.append("## Tech Stack")
    if tech:
        sections.append("\n".join(f"- {t}" for t in tech))
    else:
        sections.append("- Python")

    # 4. How to Run
    sections.append("## How to Run")
    cmd_lines = "\n".join(commands)
    sections.append(f"```bash\n{cmd_lines}\n```")

    # 5. Project Structure
    sections.append("## Project Structure")
    if project_dir is not None:
        tree = build_tree(project_dir)
        if tree:
            sections.append(f"```\n{tree}\n```")
        else:
            sections.append("```\n.\n```")
    else:
        sections.append("```\n.\n```")

    return "\n\n".join(sections) + "\n"


def generate_readme_from_metadata(metadata: ProjectMetadata) -> str:
    """Generate a README from a ``ProjectMetadata`` instance."""
    return generate_readme(
        title=metadata.title,
        description=metadata.description,
        tech_stack=metadata.tech_stack,
        run_commands=metadata.run_commands or None,
        project_dir=metadata.project_dir,
    )


def write_readme(project_dir: str | Path, content: str) -> Path:
    """Write *content* to ``README.md`` inside *project_dir*.

    Args:
        project_dir: Target directory (created if it doesn't exist).
        content: README content to write.

    Returns:
        Path to the written README.md file.
    """
    target = Path(project_dir)
    target.mkdir(parents=True, exist_ok=True)
    readme_path = target / "README.md"
    readme_path.write_text(content, encoding="utf-8")
    logger.info("Wrote README.md to %s", readme_path)
    return readme_path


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
        description="Generate a standardized project README.md."
    )
    parser.add_argument(
        "project_dir",
        help="Path to the project directory (used for structure tree and output).",
    )
    parser.add_argument(
        "--title", required=True, help="Project title (H1 heading)."
    )
    parser.add_argument(
        "--description", required=True, help="Project description."
    )
    parser.add_argument(
        "--tech",
        nargs="*",
        default=None,
        help="Tech stack items (e.g., --tech Python FastAPI ChromaDB).",
    )
    parser.add_argument(
        "--run-commands",
        nargs="*",
        default=None,
        help="Custom run commands (each as a separate argument).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the README to stdout instead of writing to file.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    project_dir = Path(args.project_dir)

    content = generate_readme(
        title=args.title,
        description=args.description,
        tech_stack=args.tech,
        run_commands=args.run_commands,
        project_dir=project_dir if project_dir.is_dir() else None,
    )

    if args.dry_run:
        print(content)
    else:
        if not project_dir.is_dir():
            logger.error("Project directory not found: %s", project_dir)
            return 1
        write_readme(project_dir, content)
        logger.info("README.md generated successfully.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
