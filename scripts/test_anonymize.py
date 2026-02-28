"""Tests for the anonymize module."""

from pathlib import Path

import pytest

from anonymize import (
    anonymize_content,
    anonymize_directory,
    anonymize_file,
    is_text_file,
    read_text_file,
    rename_items,
    verify_no_forbidden_terms,
)


# ---------------------------------------------------------------------------
# is_text_file
# ---------------------------------------------------------------------------

class TestIsTextFile:
    @pytest.mark.parametrize(
        "name",
        ["script.py", "README.md", "config.json", "data.yaml", "data.yml",
         "notes.txt", "notebook.ipynb", "deps.toml"],
    )
    def test_text_extensions_accepted(self, name: str):
        assert is_text_file(Path(name)) is True

    @pytest.mark.parametrize(
        "name",
        ["image.png", "model.h5", "archive.zip", "binary.pkl", "photo.jpg"],
    )
    def test_binary_extensions_rejected(self, name: str):
        assert is_text_file(Path(name)) is False


# ---------------------------------------------------------------------------
# read_text_file
# ---------------------------------------------------------------------------

class TestReadTextFile:
    def test_reads_utf8(self, tmp_path: Path):
        f = tmp_path / "utf8.txt"
        f.write_text("hello world", encoding="utf-8")
        assert read_text_file(f) == "hello world"

    def test_falls_back_to_latin1(self, tmp_path: Path):
        f = tmp_path / "latin1.txt"
        f.write_bytes("caf\xe9".encode("latin-1"))
        content = read_text_file(f)
        assert content is not None
        assert "caf" in content

    def test_returns_none_for_missing_file(self, tmp_path: Path):
        f = tmp_path / "missing.txt"
        assert read_text_file(f) is None


# ---------------------------------------------------------------------------
# anonymize_content
# ---------------------------------------------------------------------------

class TestAnonymizeContent:
    def test_replaces_flowpay_with_generic(self):
        result = anonymize_content("Built for FlowPay as a demo.")
        assert "FlowPay" not in result
        assert "a news platform" in result

    def test_replaces_flowpay_case_insensitive(self):
        result = anonymize_content("The flowpay project uses embeddings.")
        assert "flowpay" not in result
        assert "a news platform" in result

    def test_removes_ericsson(self):
        result = anonymize_content("Developed at Ericsson for testing.")
        assert "Ericsson" not in result

    def test_removes_ericsson_case_insensitive(self):
        result = anonymize_content("The ericsson solution works well.")
        assert "ericsson" not in result

    def test_replaces_github_flowpay_url(self):
        url = "https://github.com/jcinert/Experiments/blob/main/Assesments/FlowPay/retrieval_system/img/pipeline.png"
        result = anonymize_content(f"![Pipeline]({url})")
        assert "FlowPay" not in result
        assert "Assesments" not in result
        assert "img/" in result

    def test_replaces_github_ericsson_url(self):
        url = "https://github.com/user/repo/blob/main/Assesments/Ericsson/solution/v1/README.md"
        result = anonymize_content(f"See [{url}]({url})")
        assert "Ericsson" not in result
        assert "Assesments" not in result

    def test_replaces_assesments_path_reference(self):
        result = anonymize_content("Located at Assesments/FlowPay/retrieval_system/config.json")
        assert "Assesments" not in result
        assert "FlowPay" not in result

    def test_no_change_for_clean_text(self):
        text = "This is a clean project with no company names."
        assert anonymize_content(text) == text


# ---------------------------------------------------------------------------
# anonymize_file
# ---------------------------------------------------------------------------

class TestAnonymizeFile:
    def test_modifies_file_with_forbidden_terms(self, tmp_path: Path):
        f = tmp_path / "readme.md"
        f.write_text("# FlowPay Retrieval System\n", encoding="utf-8")
        assert anonymize_file(f) is True
        content = f.read_text(encoding="utf-8")
        assert "FlowPay" not in content

    def test_no_modification_for_clean_file(self, tmp_path: Path):
        f = tmp_path / "clean.py"
        f.write_text("print('hello')\n", encoding="utf-8")
        assert anonymize_file(f) is False


# ---------------------------------------------------------------------------
# rename_items
# ---------------------------------------------------------------------------

class TestRenameItems:
    def test_renames_assessment_folder(self, tmp_path: Path):
        folder = tmp_path / "assessment_data"
        folder.mkdir()
        renames = rename_items(tmp_path)
        assert len(renames) == 1
        assert (tmp_path / "projects_data").is_dir()

    def test_renames_assesment_typo(self, tmp_path: Path):
        folder = tmp_path / "assesment_results"
        folder.mkdir()
        renames = rename_items(tmp_path)
        assert len(renames) == 1
        assert (tmp_path / "projects_results").is_dir()

    def test_renames_interview_file(self, tmp_path: Path):
        f = tmp_path / "interview_notes.txt"
        f.write_text("notes")
        renames = rename_items(tmp_path)
        assert len(renames) == 1
        assert (tmp_path / "task_notes.txt").is_file()

    def test_no_rename_for_clean_names(self, tmp_path: Path):
        folder = tmp_path / "data"
        folder.mkdir()
        f = tmp_path / "readme.md"
        f.write_text("clean")
        renames = rename_items(tmp_path)
        assert len(renames) == 0

    def test_renames_nested_paths_deepest_first(self, tmp_path: Path):
        parent = tmp_path / "assessment"
        child = parent / "interview_file.txt"
        parent.mkdir()
        child.write_text("data")
        renames = rename_items(tmp_path)
        # Child renamed first, then parent
        assert len(renames) == 2
        assert (tmp_path / "projects" / "task_file.txt").is_file()


# ---------------------------------------------------------------------------
# anonymize_directory
# ---------------------------------------------------------------------------

class TestAnonymizeDirectory:
    def test_full_pipeline(self, tmp_path: Path):
        # Create a mini project with forbidden terms
        readme = tmp_path / "README.md"
        readme.write_text("# FlowPay Project\nBuilt for Ericsson.\n", encoding="utf-8")
        config = tmp_path / "config.json"
        config.write_text('{"name": "flowpay-system"}', encoding="utf-8")
        img = tmp_path / "image.png"
        img.write_bytes(b"\x89PNG")  # binary — should be skipped

        result = anonymize_directory(tmp_path)

        assert result.files_processed == 2
        assert result.files_modified == 2
        assert "FlowPay" not in readme.read_text()
        assert "Ericsson" not in readme.read_text()
        assert "flowpay" not in config.read_text()

    def test_raises_for_missing_directory(self):
        with pytest.raises(FileNotFoundError):
            anonymize_directory("/nonexistent/path/xyz")

    def test_renames_and_anonymizes(self, tmp_path: Path):
        folder = tmp_path / "assessment_data"
        folder.mkdir()
        f = folder / "notes.md"
        f.write_text("FlowPay notes here.")

        result = anonymize_directory(tmp_path)

        assert len(result.items_renamed) >= 1
        assert (tmp_path / "projects_data").is_dir()
        # Content should also be anonymized
        new_file = tmp_path / "projects_data" / "notes.md"
        assert "FlowPay" not in new_file.read_text()


# ---------------------------------------------------------------------------
# verify_no_forbidden_terms
# ---------------------------------------------------------------------------

class TestVerifyNoForbiddenTerms:
    def test_clean_directory_returns_empty(self, tmp_path: Path):
        f = tmp_path / "clean.py"
        f.write_text("print('hello')\n")
        assert verify_no_forbidden_terms(tmp_path) == []

    def test_detects_forbidden_content(self, tmp_path: Path):
        f = tmp_path / "readme.md"
        f.write_text("Built for FlowPay.\n")
        violations = verify_no_forbidden_terms(tmp_path)
        assert len(violations) >= 1
        assert any(v.term.lower() == "flowpay" for v in violations)

    def test_detects_forbidden_name(self, tmp_path: Path):
        folder = tmp_path / "assessment_data"
        folder.mkdir()
        violations = verify_no_forbidden_terms(tmp_path)
        assert len(violations) >= 1
        assert any(v.term == "assessment" for v in violations)

    def test_detects_ericsson_in_content(self, tmp_path: Path):
        f = tmp_path / "notes.txt"
        f.write_text("Ericsson solution v1\n")
        violations = verify_no_forbidden_terms(tmp_path)
        assert any(v.term.lower() == "ericsson" for v in violations)

    def test_after_anonymization_is_clean(self, tmp_path: Path):
        f = tmp_path / "readme.md"
        f.write_text("# FlowPay System\nEricsson project.\n")
        anonymize_directory(tmp_path)
        violations = verify_no_forbidden_terms(tmp_path)
        assert violations == []
