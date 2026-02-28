"""Tests for the generate_readme module."""

from pathlib import Path

import pytest

from generate_readme import (
    ProjectMetadata,
    build_tree,
    generate_readme,
    generate_readme_from_metadata,
    write_readme,
)


# ---------------------------------------------------------------------------
# build_tree
# ---------------------------------------------------------------------------

class TestBuildTree:
    def test_empty_dir_returns_dot(self, tmp_path: Path):
        tree = build_tree(tmp_path)
        assert tree == "."

    def test_single_file(self, tmp_path: Path):
        (tmp_path / "main.py").write_text("code")
        tree = build_tree(tmp_path)
        assert "main.py" in tree
        assert "└── main.py" in tree

    def test_multiple_files_sorted(self, tmp_path: Path):
        (tmp_path / "b.py").write_text("")
        (tmp_path / "a.py").write_text("")
        tree = build_tree(tmp_path)
        lines = tree.splitlines()
        # Files should be sorted alphabetically
        assert "a.py" in lines[1]
        assert "b.py" in lines[2]

    def test_dirs_before_files(self, tmp_path: Path):
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "app.py").write_text("")
        (tmp_path / "README.md").write_text("")
        tree = build_tree(tmp_path)
        lines = tree.splitlines()
        # Directory "src" should come before file "README.md"
        src_idx = next(i for i, l in enumerate(lines) if "src" in l)
        readme_idx = next(i for i, l in enumerate(lines) if "README.md" in l)
        assert src_idx < readme_idx

    def test_skips_venv(self, tmp_path: Path):
        (tmp_path / ".venv").mkdir()
        (tmp_path / ".venv" / "lib.py").write_text("")
        (tmp_path / "main.py").write_text("")
        tree = build_tree(tmp_path)
        assert ".venv" not in tree

    def test_skips_pycache(self, tmp_path: Path):
        (tmp_path / "__pycache__").mkdir()
        (tmp_path / "main.py").write_text("")
        tree = build_tree(tmp_path)
        assert "__pycache__" not in tree

    def test_skips_git(self, tmp_path: Path):
        (tmp_path / ".git").mkdir()
        (tmp_path / "main.py").write_text("")
        tree = build_tree(tmp_path)
        assert ".git" not in tree

    def test_nested_structure(self, tmp_path: Path):
        (tmp_path / "src" / "utils").mkdir(parents=True)
        (tmp_path / "src" / "utils" / "helper.py").write_text("")
        (tmp_path / "src" / "main.py").write_text("")
        tree = build_tree(tmp_path)
        assert "src" in tree
        assert "utils" in tree
        assert "helper.py" in tree
        assert "main.py" in tree

    def test_max_depth_limits_recursion(self, tmp_path: Path):
        (tmp_path / "a" / "b" / "c" / "d").mkdir(parents=True)
        (tmp_path / "a" / "b" / "c" / "d" / "deep.py").write_text("")
        tree = build_tree(tmp_path, max_depth=2)
        assert "a" in tree
        assert "b" in tree
        # depth 2 means we see a/ and a/b/ but not a/b/c/
        assert "deep.py" not in tree

    def test_nonexistent_dir_returns_empty(self, tmp_path: Path):
        tree = build_tree(tmp_path / "nonexistent")
        assert tree == ""

    def test_tree_connectors(self, tmp_path: Path):
        (tmp_path / "first.py").write_text("")
        (tmp_path / "second.py").write_text("")
        tree = build_tree(tmp_path)
        assert "├── " in tree
        assert "└── " in tree


# ---------------------------------------------------------------------------
# generate_readme
# ---------------------------------------------------------------------------

class TestGenerateReadme:
    def test_contains_title(self):
        content = generate_readme(title="My Project", description="A test.")
        assert content.startswith("# My Project\n")

    def test_contains_description_section(self):
        content = generate_readme(title="Test", description="Does cool things.")
        assert "## Description" in content
        assert "Does cool things." in content

    def test_contains_tech_stack_section(self):
        content = generate_readme(
            title="Test", description="Desc", tech_stack=["Python", "FastAPI"]
        )
        assert "## Tech Stack" in content
        assert "- Python" in content
        assert "- FastAPI" in content

    def test_default_tech_stack_is_python(self):
        content = generate_readme(title="Test", description="Desc")
        assert "## Tech Stack" in content
        assert "- Python" in content

    def test_contains_how_to_run_section(self):
        content = generate_readme(title="Test", description="Desc")
        assert "## How to Run" in content
        assert "uv sync" in content
        assert "uv run" in content

    def test_custom_run_commands(self):
        cmds = ["pip install -r requirements.txt", "python main.py"]
        content = generate_readme(
            title="Test", description="Desc", run_commands=cmds
        )
        assert "pip install -r requirements.txt" in content
        assert "python main.py" in content

    def test_contains_project_structure_section(self):
        content = generate_readme(title="Test", description="Desc")
        assert "## Project Structure" in content

    def test_project_structure_from_dir(self, tmp_path: Path):
        (tmp_path / "main.py").write_text("")
        (tmp_path / "config.json").write_text("{}")
        content = generate_readme(
            title="Test", description="Desc", project_dir=tmp_path
        )
        assert "main.py" in content
        assert "config.json" in content

    def test_project_structure_placeholder_when_no_dir(self):
        content = generate_readme(title="Test", description="Desc")
        assert "```\n.\n```" in content

    def test_all_required_sections_present(self):
        content = generate_readme(
            title="Test Project",
            description="A description.",
            tech_stack=["Python"],
        )
        assert "# Test Project" in content
        assert "## Description" in content
        assert "## Tech Stack" in content
        assert "## How to Run" in content
        assert "## Project Structure" in content

    def test_ends_with_newline(self):
        content = generate_readme(title="Test", description="Desc")
        assert content.endswith("\n")


# ---------------------------------------------------------------------------
# generate_readme_from_metadata
# ---------------------------------------------------------------------------

class TestGenerateReadmeFromMetadata:
    def test_basic_metadata(self):
        meta = ProjectMetadata(
            title="RAG Chat",
            description="A RAG chatbot.",
            tech_stack=["Python", "LangChain", "ChromaDB"],
        )
        content = generate_readme_from_metadata(meta)
        assert "# RAG Chat" in content
        assert "A RAG chatbot." in content
        assert "- LangChain" in content

    def test_metadata_with_project_dir(self, tmp_path: Path):
        (tmp_path / "app.py").write_text("")
        meta = ProjectMetadata(
            title="Test",
            description="Desc",
            project_dir=tmp_path,
        )
        content = generate_readme_from_metadata(meta)
        assert "app.py" in content

    def test_metadata_with_custom_commands(self):
        meta = ProjectMetadata(
            title="Test",
            description="Desc",
            run_commands=["make install", "make run"],
        )
        content = generate_readme_from_metadata(meta)
        assert "make install" in content
        assert "make run" in content


# ---------------------------------------------------------------------------
# write_readme
# ---------------------------------------------------------------------------

class TestWriteReadme:
    def test_writes_readme_file(self, tmp_path: Path):
        content = "# Test\n\nHello.\n"
        path = write_readme(tmp_path, content)
        assert path == tmp_path / "README.md"
        assert path.read_text(encoding="utf-8") == content

    def test_creates_directory_if_needed(self, tmp_path: Path):
        target = tmp_path / "new" / "project"
        content = "# New\n"
        path = write_readme(target, content)
        assert path.exists()
        assert path.read_text(encoding="utf-8") == content

    def test_overwrites_existing_readme(self, tmp_path: Path):
        readme = tmp_path / "README.md"
        readme.write_text("old content")
        write_readme(tmp_path, "new content")
        assert readme.read_text() == "new content"


# ---------------------------------------------------------------------------
# Integration: full pipeline
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_generate_and_write(self, tmp_path: Path):
        # Create a project structure
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "main.py").write_text("print('hello')")
        (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")

        content = generate_readme(
            title="Test Project",
            description="A test project for validation.",
            tech_stack=["Python", "pytest"],
            project_dir=tmp_path,
        )
        path = write_readme(tmp_path, content)

        written = path.read_text(encoding="utf-8")
        assert "# Test Project" in written
        assert "## Description" in written
        assert "## Tech Stack" in written
        assert "## How to Run" in written
        assert "## Project Structure" in written
        assert "main.py" in written
        assert "pyproject.toml" in written

    def test_readme_passes_validation_check(self, tmp_path: Path):
        """Verify generated README passes the portfolio validation Property 2."""
        import re

        content = generate_readme(
            title="My Project",
            description="A detailed description of the project.",
            tech_stack=["Python", "FastAPI"],
            project_dir=tmp_path,
        )

        # Check H1 title
        assert re.search(r"^# .+", content, re.MULTILINE)
        # Check Description section
        assert re.search(r"^## Description", content, re.MULTILINE | re.IGNORECASE)
        # Check required sections
        for section in ["Tech Stack", "How to Run", "Project Structure"]:
            assert re.search(
                rf"^## {re.escape(section)}", content, re.MULTILINE | re.IGNORECASE
            ), f"Missing section: {section}"
