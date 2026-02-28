"""Tests for the validate_portfolio module."""

import json
from pathlib import Path

from validate_portfolio import (
    CheckResult,
    ValidationResult,
    check_branch_naming,
    check_category_structure,
    check_dependency_file,
    check_gitignore_completeness,
    check_kebab_case_naming,
    check_no_excluded_files,
    check_no_forbidden_terms,
    check_notebook_markdown,
    check_readme_completeness,
    check_root_readme_coverage,
    check_source_preservation,
    validate_portfolio,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_project(root: Path, category: str, name: str, *, readme: bool = True, pyproject: bool = True) -> Path:
    """Create a minimal project folder under root/category/name."""
    proj = root / category / name
    proj.mkdir(parents=True, exist_ok=True)
    if readme:
        (proj / "README.md").write_text(
            f"# {name.replace('-', ' ').title()}\n\n"
            "A project description that is long enough to count.\n\n"
            "## Description\n\nDetailed description here.\n\n"
            "## Tech Stack\n\n- Python\n\n"
            "## How to Run\n\n```bash\nuv sync\n```\n\n"
            "## Project Structure\n\n```\n.\n```\n"
        )
    if pyproject:
        (proj / "pyproject.toml").write_text('[project]\nname = "test"\n')
    return proj


def _make_portfolio(root: Path) -> None:
    """Create a minimal valid portfolio structure."""
    # Root files
    (root / ".gitignore").write_text(
        ".venv/\n__pycache__/\n*.pyc\n.env\nvector_db/\n"
        "*.h5\n.vscode/\n.idea/\n.amltmp\n.amltemp\n"
        ".ipynb_aml_checkpoints/\n"
    )
    (root / "README.md").write_text(
        "# Portfolio\n\n"
        "## Projects\n\n"
        "- rag-chat-local-files\n"
        "- rag-chat-website\n"
        "- semantic-news-retrieval\n"
        "- edtech-ai\n"
        "- topic-modeling-tweets\n"
        "- bitcoin-price-prediction\n"
        "- prophet-forecasting\n"
        "- synthetic-time-series\n"
        "- process-mining\n"
    )
    (root / "scripts").mkdir(exist_ok=True)

    # Create all expected projects
    for proj_path in [
        ("llm", "rag-chat-local-files"),
        ("llm", "rag-chat-website"),
        ("llm", "semantic-news-retrieval"),
        ("llm", "edtech-ai"),
        ("nlp", "topic-modeling-tweets"),
        ("time-series", "bitcoin-price-prediction"),
        ("time-series", "prophet-forecasting"),
        ("time-series", "synthetic-time-series"),
        ("data-analysis", "process-mining"),
    ]:
        _make_project(root, proj_path[0], proj_path[1])


# ---------------------------------------------------------------------------
# Property 1: Kebab-case folder naming
# ---------------------------------------------------------------------------

class TestKebabCaseNaming:
    def test_valid_kebab_case_dirs(self, tmp_path: Path):
        (tmp_path / "llm").mkdir()
        (tmp_path / "time-series").mkdir()
        (tmp_path / "data-analysis").mkdir()
        result = check_kebab_case_naming(tmp_path)
        assert result.passed

    def test_uppercase_dir_fails(self, tmp_path: Path):
        (tmp_path / "LLM").mkdir()
        result = check_kebab_case_naming(tmp_path)
        assert not result.passed
        assert any("LLM" in d for d in result.details)

    def test_underscore_dir_fails(self, tmp_path: Path):
        (tmp_path / "my_project").mkdir()
        result = check_kebab_case_naming(tmp_path)
        assert not result.passed

    def test_nested_dirs_checked(self, tmp_path: Path):
        (tmp_path / "llm" / "rag-chat").mkdir(parents=True)
        (tmp_path / "llm" / "Bad_Name").mkdir()
        result = check_kebab_case_naming(tmp_path)
        assert not result.passed
        assert any("Bad_Name" in d for d in result.details)


# ---------------------------------------------------------------------------
# Property 2: README completeness
# ---------------------------------------------------------------------------

class TestReadmeCompleteness:
    def test_complete_readme_passes(self, tmp_path: Path):
        _make_project(tmp_path, "llm", "test-project")
        result = check_readme_completeness(tmp_path)
        assert result.passed

    def test_missing_readme_fails(self, tmp_path: Path):
        _make_project(tmp_path, "llm", "test-project", readme=False)
        result = check_readme_completeness(tmp_path)
        assert not result.passed
        assert any("Missing README" in d for d in result.details)

    def test_missing_tech_stack_fails(self, tmp_path: Path):
        proj = tmp_path / "llm" / "test-project"
        proj.mkdir(parents=True)
        (proj / "README.md").write_text(
            "# Test\n\n## Description\n\nSome text.\n\n"
            "## How to Run\n\nRun it.\n\n## Project Structure\n\n```\n.\n```\n"
        )
        result = check_readme_completeness(tmp_path)
        assert not result.passed
        assert any("Tech Stack" in d for d in result.details)

    def test_missing_h1_fails(self, tmp_path: Path):
        proj = tmp_path / "llm" / "test-project"
        proj.mkdir(parents=True)
        (proj / "README.md").write_text(
            "## Description\n\nSome text.\n\n"
            "## Tech Stack\n\n- Python\n\n"
            "## How to Run\n\nRun it.\n\n## Project Structure\n\n```\n.\n```\n"
        )
        result = check_readme_completeness(tmp_path)
        assert not result.passed
        assert any("H1 title" in d for d in result.details)

    def test_no_projects_fails(self, tmp_path: Path):
        result = check_readme_completeness(tmp_path)
        assert not result.passed


# ---------------------------------------------------------------------------
# Property 3: Dependency file presence
# ---------------------------------------------------------------------------

class TestDependencyFile:
    def test_pyproject_present_passes(self, tmp_path: Path):
        _make_project(tmp_path, "llm", "test-project")
        result = check_dependency_file(tmp_path)
        assert result.passed

    def test_missing_pyproject_fails(self, tmp_path: Path):
        _make_project(tmp_path, "llm", "test-project", pyproject=False)
        result = check_dependency_file(tmp_path)
        assert not result.passed
        assert any("pyproject.toml" in d for d in result.details)


# ---------------------------------------------------------------------------
# Property 4: Notebook markdown quality
# ---------------------------------------------------------------------------

class TestNotebookMarkdown:
    def test_notebook_with_header_passes(self, tmp_path: Path):
        nb = {
            "cells": [
                {"cell_type": "markdown", "source": ["# My Notebook\n", "Description"]},
                {"cell_type": "code", "source": ["print('hello')"]},
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        (tmp_path / "test.ipynb").write_text(json.dumps(nb))
        result = check_notebook_markdown(tmp_path)
        assert result.passed

    def test_notebook_without_header_fails(self, tmp_path: Path):
        nb = {
            "cells": [
                {"cell_type": "markdown", "source": ["No header here"]},
                {"cell_type": "code", "source": ["x = 1"]},
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        (tmp_path / "test.ipynb").write_text(json.dumps(nb))
        result = check_notebook_markdown(tmp_path)
        assert not result.passed

    def test_no_notebooks_passes(self, tmp_path: Path):
        (tmp_path / "main.py").write_text("print('hi')")
        result = check_notebook_markdown(tmp_path)
        assert result.passed

    def test_no_markdown_cells_fails(self, tmp_path: Path):
        nb = {
            "cells": [{"cell_type": "code", "source": ["x = 1"]}],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        (tmp_path / "test.ipynb").write_text(json.dumps(nb))
        result = check_notebook_markdown(tmp_path)
        assert not result.passed


# ---------------------------------------------------------------------------
# Property 5: No excluded files or folders
# ---------------------------------------------------------------------------

class TestNoExcludedFiles:
    def test_clean_dir_passes(self, tmp_path: Path):
        (tmp_path / "src").mkdir()
        (tmp_path / "main.py").write_text("code")
        result = check_no_excluded_files(tmp_path)
        assert result.passed

    def test_venv_fails(self, tmp_path: Path):
        (tmp_path / ".venv").mkdir()
        result = check_no_excluded_files(tmp_path)
        assert not result.passed

    def test_pycache_fails(self, tmp_path: Path):
        (tmp_path / "__pycache__").mkdir()
        result = check_no_excluded_files(tmp_path)
        assert not result.passed

    def test_env_file_fails(self, tmp_path: Path):
        (tmp_path / ".env").write_text("SECRET=x")
        result = check_no_excluded_files(tmp_path)
        assert not result.passed

    def test_h5_file_fails(self, tmp_path: Path):
        (tmp_path / "model.h5").write_bytes(b"\x00")
        result = check_no_excluded_files(tmp_path)
        assert not result.passed

    def test_zip_file_fails(self, tmp_path: Path):
        (tmp_path / "data.zip").write_bytes(b"\x00")
        result = check_no_excluded_files(tmp_path)
        assert not result.passed

    def test_ssl_workaround_fails(self, tmp_path: Path):
        (tmp_path / "ssl_workaround.py").write_text("hack")
        result = check_no_excluded_files(tmp_path)
        assert not result.passed

    def test_streamlit_top_level_fails(self, tmp_path: Path):
        (tmp_path / "Streamlit").mkdir()
        result = check_no_excluded_files(tmp_path)
        assert not result.passed


# ---------------------------------------------------------------------------
# Property 6: Gitignore completeness
# ---------------------------------------------------------------------------

class TestGitignoreCompleteness:
    def test_complete_gitignore_passes(self, tmp_path: Path):
        (tmp_path / ".gitignore").write_text(
            ".venv/\n__pycache__/\n*.pyc\n.env\nvector_db/\n"
            "*.h5\n.vscode/\n.idea/\n.amltmp\n.amltemp\n"
            ".ipynb_aml_checkpoints/\n"
        )
        result = check_gitignore_completeness(tmp_path)
        assert result.passed

    def test_missing_pattern_fails(self, tmp_path: Path):
        (tmp_path / ".gitignore").write_text(
            ".venv/\n__pycache__/\n*.pyc\n.env\n"
        )
        result = check_gitignore_completeness(tmp_path)
        assert not result.passed
        assert any("vector_db" in d for d in result.details)

    def test_missing_gitignore_fails(self, tmp_path: Path):
        result = check_gitignore_completeness(tmp_path)
        assert not result.passed
        assert any("Missing" in d for d in result.details)

    def test_pattern_without_trailing_slash_matches(self, tmp_path: Path):
        # .venv (without slash) should match .venv/ requirement
        (tmp_path / ".gitignore").write_text(
            ".venv\n__pycache__\n*.pyc\n.env\nvector_db\n"
            "*.h5\n.vscode\n.idea\n.amltmp\n.amltemp\n"
            ".ipynb_aml_checkpoints\n"
        )
        result = check_gitignore_completeness(tmp_path)
        assert result.passed


# ---------------------------------------------------------------------------
# Property 7: Root README project coverage
# ---------------------------------------------------------------------------

class TestRootReadmeCoverage:
    def test_all_projects_referenced(self, tmp_path: Path):
        _make_project(tmp_path, "llm", "rag-chat")
        (tmp_path / "README.md").write_text("# Portfolio\n\n- rag-chat\n")
        result = check_root_readme_coverage(tmp_path)
        assert result.passed

    def test_missing_project_reference_fails(self, tmp_path: Path):
        _make_project(tmp_path, "llm", "rag-chat")
        _make_project(tmp_path, "nlp", "topic-model")
        (tmp_path / "README.md").write_text("# Portfolio\n\n- rag-chat\n")
        result = check_root_readme_coverage(tmp_path)
        assert not result.passed
        assert any("topic-model" in d for d in result.details)

    def test_missing_readme_fails(self, tmp_path: Path):
        _make_project(tmp_path, "llm", "test")
        result = check_root_readme_coverage(tmp_path)
        assert not result.passed


# ---------------------------------------------------------------------------
# Property 8: Branch naming convention
# ---------------------------------------------------------------------------

class TestBranchNaming:
    def test_no_git_repo_skips(self, tmp_path: Path):
        result = check_branch_naming(tmp_path)
        assert result.passed
        assert any("Not a Git" in d for d in result.details)

    def test_valid_branches_pass(self, tmp_path: Path):
        # Create a minimal .git structure
        refs = tmp_path / ".git" / "refs" / "heads" / "project"
        refs.mkdir(parents=True)
        (refs / "rag-chat").write_text("abc123")
        _make_project(tmp_path, "llm", "rag-chat")
        result = check_branch_naming(tmp_path)
        assert result.passed

    def test_mismatched_branch_fails(self, tmp_path: Path):
        refs = tmp_path / ".git" / "refs" / "heads" / "project"
        refs.mkdir(parents=True)
        (refs / "nonexistent-project").write_text("abc123")
        _make_project(tmp_path, "llm", "rag-chat")
        result = check_branch_naming(tmp_path)
        assert not result.passed


# ---------------------------------------------------------------------------
# Property 9: Source repo preservation
# ---------------------------------------------------------------------------

class TestSourcePreservation:
    def test_no_source_skips(self, tmp_path: Path):
        result = check_source_preservation(tmp_path, None)
        assert result.passed
        assert any("skipping" in d.lower() for d in result.details)

    def test_first_run_stores_hash(self, tmp_path: Path):
        portfolio = tmp_path / "portfolio"
        portfolio.mkdir()
        (portfolio / "scripts").mkdir()
        source = tmp_path / "source"
        source.mkdir()
        (source / "file.py").write_text("code")

        result = check_source_preservation(portfolio, source)
        assert result.passed
        assert (portfolio / "scripts" / ".source_hash").is_file()

    def test_unchanged_source_passes(self, tmp_path: Path):
        portfolio = tmp_path / "portfolio"
        portfolio.mkdir()
        (portfolio / "scripts").mkdir()
        source = tmp_path / "source"
        source.mkdir()
        (source / "file.py").write_text("code")

        # First run — stores hash
        check_source_preservation(portfolio, source)
        # Second run — should match
        result = check_source_preservation(portfolio, source)
        assert result.passed

    def test_modified_source_fails(self, tmp_path: Path):
        portfolio = tmp_path / "portfolio"
        portfolio.mkdir()
        (portfolio / "scripts").mkdir()
        source = tmp_path / "source"
        source.mkdir()
        (source / "file.py").write_text("original")

        # First run — stores hash
        check_source_preservation(portfolio, source)
        # Modify source
        (source / "file.py").write_text("modified")
        # Second run — should fail
        result = check_source_preservation(portfolio, source)
        assert not result.passed


# ---------------------------------------------------------------------------
# Property 10: No forbidden terms
# ---------------------------------------------------------------------------

class TestNoForbiddenTerms:
    def test_clean_portfolio_passes(self, tmp_path: Path):
        (tmp_path / "main.py").write_text("print('hello')")
        result = check_no_forbidden_terms(tmp_path)
        assert result.passed

    def test_flowpay_in_content_fails(self, tmp_path: Path):
        (tmp_path / "readme.md").write_text("Built for FlowPay.")
        result = check_no_forbidden_terms(tmp_path)
        assert not result.passed

    def test_ericsson_in_content_fails(self, tmp_path: Path):
        (tmp_path / "notes.txt").write_text("Ericsson solution")
        result = check_no_forbidden_terms(tmp_path)
        assert not result.passed

    def test_assessment_in_name_fails(self, tmp_path: Path):
        (tmp_path / "assessment_data").mkdir()
        result = check_no_forbidden_terms(tmp_path)
        assert not result.passed

    def test_interview_in_name_fails(self, tmp_path: Path):
        (tmp_path / "interview_notes.txt").write_text("notes")
        result = check_no_forbidden_terms(tmp_path)
        assert not result.passed

    def test_case_insensitive_content_check(self, tmp_path: Path):
        (tmp_path / "readme.md").write_text("FLOWPAY is great")
        result = check_no_forbidden_terms(tmp_path)
        assert not result.passed


# ---------------------------------------------------------------------------
# Property 11: Category structure
# ---------------------------------------------------------------------------

class TestCategoryStructure:
    def test_valid_categories_pass(self, tmp_path: Path):
        for cat in ["llm", "nlp", "time-series", "data-analysis"]:
            (tmp_path / cat).mkdir()
        result = check_category_structure(tmp_path)
        assert result.passed

    def test_invalid_category_fails(self, tmp_path: Path):
        (tmp_path / "llm").mkdir()
        (tmp_path / "random-stuff").mkdir()
        result = check_category_structure(tmp_path)
        assert not result.passed
        assert any("random-stuff" in d for d in result.details)

    def test_non_category_items_ignored(self, tmp_path: Path):
        (tmp_path / "llm").mkdir()
        (tmp_path / ".git").mkdir()
        (tmp_path / "scripts").mkdir()
        (tmp_path / "README.md").write_text("# Portfolio")
        (tmp_path / ".gitignore").write_text("*.pyc")
        result = check_category_structure(tmp_path)
        assert result.passed


# ---------------------------------------------------------------------------
# Integration: validate_portfolio
# ---------------------------------------------------------------------------

class TestValidatePortfolio:
    def test_valid_portfolio_passes(self, tmp_path: Path):
        _make_portfolio(tmp_path)
        result = validate_portfolio(tmp_path)
        assert result.all_passed
        assert "11/11" in result.summary

    def test_returns_all_11_checks(self, tmp_path: Path):
        _make_portfolio(tmp_path)
        result = validate_portfolio(tmp_path)
        assert len(result.checks) == 11

    def test_validation_result_summary(self):
        vr = ValidationResult(checks=[
            CheckResult(name="test1", passed=True),
            CheckResult(name="test2", passed=False),
        ])
        assert not vr.all_passed
        assert "1/2" in vr.summary
