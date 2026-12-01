# pyright: strict
"""Tests for the data folder, where Pearlarr keeps its config, caches and logs.

`pearlarr paths` prints the folder and the files in it, so each test runs that command and compares everything it
prints.
"""

import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pearlarr.cli import pearlarr_cli


def _paths(*options: str) -> tuple[int, str]:
    """Run `pearlarr OPTIONS paths`: its exit code and what it printed."""

    result = CliRunner().invoke(pearlarr_cli, [*options, "paths"])
    return result.exit_code, result.stdout


def _files_in(folder: Path) -> str:
    """What `pearlarr paths` prints when `folder` is the data folder."""

    return (
        f"data_dir:    {folder}\n"
        f"config:      {folder / 'config.yml'}\n"
        f"cache:       {folder / 'cache.db'}\n"
        f"mappings_db: {folder / 'mappings.db'}\n"
        f"logs:        {folder / 'logs'}\n"
    )


class TestWhichFolderIsTheDataFolder:
    """`--data-dir` names it, or else `PEARLARR_DATA_DIR`, or else the OS's per-user folder for the app."""

    def test_the_env_variable_names_the_folder(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path / "from-env"))

        assert _paths() == (0, _files_in(tmp_path / "from-env"))

    def test_the_flag_wins_over_the_env_variable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path / "from-env"))

        assert _paths("--data-dir", str(tmp_path / "from-flag")) == (0, _files_in(tmp_path / "from-flag"))

    def test_a_relative_folder_is_taken_from_the_working_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PEARLARR_DATA_DIR", "from-env")

        from_env = _paths()
        from_flag = _paths("--data-dir", "from-flag")

        assert (from_env, from_flag) == (
            (0, _files_in(tmp_path / "from-env")),
            (0, _files_in(tmp_path / "from-flag")),
        )

    def test_with_neither_it_is_the_os_per_user_folder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("PEARLARR_DATA_DIR")
        home = Path.home()
        per_user_data = {
            "darwin": home / "Library" / "Application Support",
            "win32": Path(os.environ.get("LOCALAPPDATA", "")),
            "linux": Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share"),
        }

        assert _paths() == (0, _files_in(per_user_data[sys.platform] / "pearlarr"))


class TestADataFolderThatIsntThereYet:
    """A command that writes to the data folder makes it first."""

    def test_config_init_makes_the_folder_and_its_parents(self, tmp_path: Path) -> None:
        folder = tmp_path / "srv" / "pearlarr"

        result = CliRunner().invoke(pearlarr_cli, ["--data-dir", str(folder), "config", "init"])

        assert (result.exit_code, (folder / "config.yml").is_file()) == (0, True)
