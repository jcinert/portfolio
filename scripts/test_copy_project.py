"""Tests for the copy_project module."""

from pathlib import Path

import pytest

from copy_project import (
    CopyResult,
    copy_multiple_sources,
    copy_project,
    should_exclude_dir,
    should_exclude_file,
)


# ---------------------------------------------------------------------------
# should_exclude_dir
# ---------------------------------------------------------------------------

class TestShouldExcludeDir:
    @pytest.mark.parametrize(
        "name",
        [".venv", "venv", "env", "__pycache__", "vector_db",
         ".ipynb_aml_checkpoints", ".git"],
    )
    def test_excluded_dirs(self, name: str):
        assert should_exclude_dir(name) is True

    @pytest.mark.parametrize(
        "name",
        ["src", "tests", "data", "config", "retrieval", "img"],
    )
    def test_allowed_dirs(self, name: str):
        assert should_exclude_dir(name) is False

    def test_meta_dir_interview(self):
        assert should_exclude_dir("interview 1") is True

    def test_meta_dir_assessment(self):
        assert should_exclude_dir("assessment_data") is True

    def test_meta_dir_assesment_typo(self):
        assert should_exclude_dir("assesment_results") is True


# ---------------------------------------------------------------------------
# should_exclude_file
# ---------------------------------------------------------------------------

class TestShouldExcludeFile:
    @pytest.mark.parametrize(
        "name",
        [".env", "ssl_workaround.py", "model.h5", "archive.zip",
         "cache.pyc", "temp.amltmp", "temp.amltemp"],
    )
    def test_excluded_files(self, name: str):
        assert should_exclude_file(name) is True

    @pytest.mark.parametrize(
        "name",
        ["main.py", "README.md", "config.json", "notebook.ipynb",
         "pyproject.toml", "requirements.txt"],
    )
    def test_allowed_files(self, name: str):
        assert should_exclude_file(name) is False

    def test_meta_file_interview(self):
        assert should_exclude_file("interview_prompt.md") is True

    def test_meta_file_assessment(self):
        assert should_exclude_file("assessment_task.pdf") is True


# ---------------------------------------------------------------------------
# copy_project
# ---------------------------------------------------------------------------

class TestCopyProject:
    def test_copies_basic_files(self, tmp_path: Path):
        src = tmp_path / "source"
        src.mkdir()
        (src / "main.py").write_text("print('hello')")
        (src / "README.md").write_text("# Project")

        dst = tmp_path / "target"
        result = copy_project(src, dst)

        assert result.files_copied == 2
        assert (dst / "main.py").exists()
        assert (dst / "README.md").exists()
        assert result.errors == []

    def test_skips_excluded_dirs(self, tmp_path: Path):
        src = tmp_path / "source"
        src.mkdir()
        (src / "main.py").write_text("code")
        venv = src / ".venv"
        venv.mkdir()
        (venv / "lib.py").write_text("lib")
        pycache = src / "__pycache__"
        pycache.mkdir()
        (pycache / "mod.pyc").write_bytes(b"\x00")

        dst = tmp_path / "target"
        result = copy_project(src, dst)

        assert result.files_copied == 1
        assert not (dst / ".venv").exists()
        assert not (dst / "__pycache__").exists()
        assert len(result.dirs_skipped) == 2

    def test_skips_excluded_files(self, tmp_path: Path):
        src = tmp_path / "source"
        src.mkdir()
        (src / "app.py").write_text("app")
        (src / ".env").write_text("SECRET=abc")
        (src / "ssl_workaround.py").write_text("hack")
        (src / "model.h5").write_bytes(b"\x00" * 10)
        (src / "data.zip").write_bytes(b"\x00")
        (src / "cache.pyc").write_bytes(b"\x00")

        dst = tmp_path / "target"
        result = copy_project(src, dst)

        assert result.files_copied == 1
        assert (dst / "app.py").exists()
        assert not (dst / ".env").exists()
        assert not (dst / "ssl_workaround.py").exists()
        assert not (dst / "model.h5").exists()
        assert len(result.files_skipped) == 5

    def test_skips_meta_files(self, tmp_path: Path):
        src = tmp_path / "source"
        src.mkdir()
        (src / "solution.py").write_text("code")
        (src / "interview_prompt.md").write_text("task description")
        (src / "assessment_readme.txt").write_text("assessment info")

        dst = tmp_path / "target"
        result = copy_project(src, dst)

        assert result.files_copied == 1
        assert (dst / "solution.py").exists()
        assert not (dst / "interview_prompt.md").exists()
        assert not (dst / "assessment_readme.txt").exists()

    def test_copies_nested_structure(self, tmp_path: Path):
        src = tmp_path / "source"
        (src / "sub" / "deep").mkdir(parents=True)
        (src / "main.py").write_text("root")
        (src / "sub" / "helper.py").write_text("helper")
        (src / "sub" / "deep" / "util.py").write_text("util")

        dst = tmp_path / "target"
        result = copy_project(src, dst)

        assert result.files_copied == 3
        assert (dst / "main.py").exists()
        assert (dst / "sub" / "helper.py").exists()
        assert (dst / "sub" / "deep" / "util.py").exists()

    def test_missing_source_logs_warning(self, tmp_path: Path):
        dst = tmp_path / "target"
        result = copy_project(tmp_path / "nonexistent", dst)

        assert result.files_copied == 0
        assert len(result.errors) == 1
        assert "not found" in result.errors[0].lower()

    def test_extra_excludes(self, tmp_path: Path):
        src = tmp_path / "source"
        src.mkdir()
        (src / "keep.py").write_text("keep")
        (src / "skip_me.py").write_text("skip")

        dst = tmp_path / "target"
        result = copy_project(src, dst, extra_excludes=["skip_me.py"])

        assert result.files_copied == 1
        assert (dst / "keep.py").exists()
        assert not (dst / "skip_me.py").exists()

    def test_preserves_file_content(self, tmp_path: Path):
        src = tmp_path / "source"
        src.mkdir()
        content = "def hello():\n    return 'world'\n"
        (src / "main.py").write_text(content)

        dst = tmp_path / "target"
        copy_project(src, dst)

        assert (dst / "main.py").read_text() == content

    def test_source_unchanged_after_copy(self, tmp_path: Path):
        src = tmp_path / "source"
        src.mkdir()
        (src / "main.py").write_text("original")
        (src / "data.txt").write_text("data")

        dst = tmp_path / "target"
        copy_project(src, dst)

        assert (src / "main.py").read_text() == "original"
        assert (src / "data.txt").read_text() == "data"


# ---------------------------------------------------------------------------
# copy_multiple_sources
# ---------------------------------------------------------------------------

class TestCopyMultipleSources:
    def test_merges_two_sources(self, tmp_path: Path):
        src1 = tmp_path / "src1"
        src1.mkdir()
        (src1 / "base.py").write_text("base")

        src2 = tmp_path / "src2"
        src2.mkdir()
        (src2 / "agent.py").write_text("agent")

        dst = tmp_path / "target"
        result = copy_multiple_sources([src1, src2], dst)

        assert result.files_copied == 2
        assert (dst / "base.py").exists()
        assert (dst / "agent.py").exists()

    def test_later_source_overwrites(self, tmp_path: Path):
        src1 = tmp_path / "src1"
        src1.mkdir()
        (src1 / "config.py").write_text("v1")

        src2 = tmp_path / "src2"
        src2.mkdir()
        (src2 / "config.py").write_text("v2")

        dst = tmp_path / "target"
        copy_multiple_sources([src1, src2], dst)

        assert (dst / "config.py").read_text() == "v2"

    def test_exclusions_apply_to_all_sources(self, tmp_path: Path):
        src1 = tmp_path / "src1"
        src1.mkdir()
        (src1 / "app.py").write_text("app")
        (src1 / ".env").write_text("SECRET")

        src2 = tmp_path / "src2"
        src2.mkdir()
        (src2 / "util.py").write_text("util")
        venv = src2 / ".venv"
        venv.mkdir()
        (venv / "pkg.py").write_text("pkg")

        dst = tmp_path / "target"
        result = copy_multiple_sources([src1, src2], dst)

        assert result.files_copied == 2
        assert not (dst / ".env").exists()
        assert not (dst / ".venv").exists()

    def test_skips_missing_source_continues(self, tmp_path: Path):
        src1 = tmp_path / "exists"
        src1.mkdir()
        (src1 / "file.py").write_text("code")

        dst = tmp_path / "target"
        result = copy_multiple_sources(
            [tmp_path / "missing", src1], dst
        )

        assert result.files_copied == 1
        assert len(result.errors) == 1
        assert (dst / "file.py").exists()
