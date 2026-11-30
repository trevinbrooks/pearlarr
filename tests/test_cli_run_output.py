# pyright: strict
"""Tests for what a run prints and where it writes, checked by what a user sees.

They cover the log level and format a run prints in, the data directory its opening line names, and a data directory,
log file or config the commands can't write or read. Most tests run the real CLI through `CliRunner` and read its exit
code and its stdout and stderr. A test calls `run_single` instead, which returns the bool the CLI turns into its exit
code, when the runner can't build the situation (a terminal) or when only that bool tells a skipped run from one that
raises. `invoke_offline` runs the CLI with every httpx request refused, so a run that gets past where it should stop
fails instead of reaching the network, and `run_scheduled_once` ends the scheduled loop at its first sleep.
"""

import json
import sys
from pathlib import Path
from typing import cast

import pytest
from typer.testing import CliRunner

from pearlarr.cli import pearlarr_cli, run_single
from pearlarr.paths import resolve_paths

from .builders import write_cache_db
from .cli_builders import (
    SKIP_NOTES,
    invoke_offline,
    needs_posix_permissions,
    nothing_configured_line,
    plain_lines,
    run_scheduled_once,
    write_current_config,
    write_data_dir_config,
)
from .fakes import TtyStringIO, strip_ansi


class TestLogLevelWiring:
    """`advanced.log_level` applies once the config is read, and `--log-level` wins over it.

    The skip notes are INFO lines that come after the read, so a config at ERROR hides them.
    """

    def test_the_config_level_is_applied_to_a_run(self) -> None:
        config = write_current_config("advanced:\n  log_level: ERROR\n")

        result = invoke_offline("run", "single")

        lines = plain_lines(result.stdout)
        assert [line for line in lines if line in SKIP_NOTES] == []
        assert lines[-1] == nothing_configured_line(config)

    def test_the_cli_override_wins_over_the_config(self) -> None:
        write_current_config("advanced:\n  log_level: ERROR\n")

        result = invoke_offline("run", "single", "--log-level", "info")

        assert [line for line in plain_lines(result.stdout) if line in SKIP_NOTES] == SKIP_NOTES

    def test_the_cli_override_wins_in_scheduled_mode_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        write_current_config("advanced:\n  log_level: ERROR\n")

        result, _ = run_scheduled_once(monkeypatch, "--log-level", "info")

        assert [line for line in plain_lines(result.stdout) if line in SKIP_NOTES] == SKIP_NOTES

    @pytest.mark.parametrize("command", ["single", "scheduled"])
    def test_the_cli_level_holds_from_the_first_line(self, command: str) -> None:
        # The flag is known before the config is read, so the opening lines obey it too.
        result = invoke_offline("run", command, "--log-level", "warning")  # a fresh data dir: no config

        assert plain_lines(result.stdout) == [
            (
                f"ERROR [Pearlarr] No config file at {resolve_paths().config_file} - a template was written - "
                "fill it in and re-run during=boot"
            )
        ]


class TestLogFormatWiring:
    """`advanced.log_format` is what both run commands print in, terminal or not, and auto is rich on a terminal.

    json is one JSON object per line. rich is the indented console layout.
    """

    @staticmethod
    def _events(stdout: str) -> list[dict[str, object]]:
        # A line that isn't JSON fails the test here.
        return [cast("dict[str, object]", json.loads(line)) for line in stdout.splitlines()]

    def test_a_json_config_prints_one_json_object_per_line(self) -> None:
        write_current_config("advanced:\n  log_format: json\n")

        result = invoke_offline("run", "single")

        assert self._events(result.stdout)[0]["event"] == "pearlarr_started"

    def test_a_json_config_prints_json_in_scheduled_mode_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        write_current_config("advanced:\n  log_format: json\n")

        result, _ = run_scheduled_once(monkeypatch)

        events = self._events(result.stdout)
        assert (events[0]["event"], events[-1]["event"]) == ("scheduled_run_started", "next_run_scheduled")

    def test_a_rich_config_prints_the_rich_layout_off_a_terminal(self) -> None:
        # The runner's stdout is no terminal, so "auto" would have printed plain lines.
        write_current_config("advanced:\n  log_format: rich\n")

        result = invoke_offline("run", "single")

        assert "  Sonarr not configured - not run" in result.stdout.splitlines()

    def test_a_rich_config_prints_the_rich_layout_in_scheduled_mode_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        write_current_config("advanced:\n  log_format: rich\n")

        result, _ = run_scheduled_once(monkeypatch)

        lines = result.stdout.splitlines()
        assert "  Sonarr not configured - not run" in lines
        assert lines[-1].startswith("Next scheduled run at ")

    def test_auto_on_a_terminal_prints_the_rich_layout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The runner's stdout is never a terminal, so this calls the command itself.
        write_current_config()
        stream = TtyStringIO()
        monkeypatch.setattr(sys, "stdout", stream)
        # Windows CI has no VT console. The fake terminal plays a modern one.
        monkeypatch.setattr("rich.console.detect_legacy_windows", lambda: False)

        assert run_single() is False

        assert "  Sonarr not configured - not run" in strip_ansi(stream.getvalue()).splitlines()


class TestUnwritableDataDir:
    """An unwritable data directory: one actionable stderr line + exit 1, no traceback.

    The data dir and its log file are checked before any logger exists, so the
    report goes straight to stderr. `config init`'s template copy and
    `cache restore`'s copy get the same treatment. An unreadable CONFIG in a
    healthy dir instead keeps the skip+retry contract - exiting would kill the
    scheduled daemon - while `config validate` reports it and exits 1.
    """

    @needs_posix_permissions
    def test_run_single_reports_and_exits_one(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ro_parent = tmp_path / "ro"
        ro_parent.mkdir()
        data_dir = ro_parent / "data"
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(data_dir))
        ro_parent.chmod(0o500)
        try:
            result = CliRunner().invoke(pearlarr_cli, ["run", "single"])
        finally:
            ro_parent.chmod(0o755)

        assert result.exit_code == 1
        assert f"Cannot write to the data directory {data_dir}" in result.stderr
        assert "PEARLARR_DATA_DIR" in result.stderr  # the remedy is named
        assert "Traceback" not in result.output

    def test_an_unwritable_log_file_reports_and_exits_one(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The Docker shape: dir writable, Pearlarr.log left root-owned by a prior
        # run. The install-time probe must abort cleanly, not strike the renderer.
        data_dir = tmp_path / "data"
        log = data_dir / "logs" / "Pearlarr.log"
        log.parent.mkdir(parents=True)
        log.write_text("root-owned\n", encoding="utf-8")
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(data_dir))
        log.chmod(0o400)
        try:
            result = CliRunner().invoke(pearlarr_cli, ["run", "single"])
        finally:
            log.chmod(0o644)

        assert result.exit_code == 1
        assert f"Cannot write to the data directory {data_dir}" in result.stderr
        assert "Traceback" not in result.output

    @needs_posix_permissions
    def test_config_init_into_a_readonly_dir_reports_cleanly(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The dir EXISTS read-only: makedirs(exist_ok=True) passes and the
        # template copy is what fails - it needs the same one-line treatment.
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(data_dir))
        data_dir.chmod(0o500)
        try:
            result = CliRunner().invoke(pearlarr_cli, ["config", "init"])
        finally:
            data_dir.chmod(0o755)

        assert result.exit_code == 1
        assert f"Cannot write to the data directory {data_dir}" in result.stderr
        assert "Traceback" not in result.output

    @needs_posix_permissions
    def test_cache_restore_into_a_readonly_dir_leaves_the_db_alone(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The temp copy beside cache.db is what fails: one line, and the live db as it was.
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(data_dir))
        write_cache_db(data_dir)
        assert CliRunner().invoke(pearlarr_cli, ["cache", "backup"]).exit_code == 0
        live = (data_dir / "cache.db").read_bytes()
        data_dir.chmod(0o500)
        try:
            result = CliRunner().invoke(pearlarr_cli, ["cache", "restore"])
        finally:
            data_dir.chmod(0o755)

        assert result.exit_code == 1
        assert result.stderr.startswith("Cache restore failed (")
        assert result.stderr.endswith(") - cache.db is left unchanged\n")
        assert (data_dir / "cache.db").read_bytes() == live

    @needs_posix_permissions
    def test_an_unreadable_config_skips_the_run_instead_of_exiting(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Handler order in load_shared_config matters twice: FileNotFoundError
        # (exit 1) must not swallow this OSError, and the OSError handler must
        # catch it before the traceback handler. Skip + retry, never exit.
        config = write_data_dir_config("sonarr:\n  url: http://s\n  api_key: k\n")
        config.chmod(0o000)
        try:
            assert run_single() is False
        finally:
            config.chmod(0o644)

        out = capsys.readouterr().out
        assert "Could not access config" in out
        assert "skipping this run" in out
        assert "Traceback" not in out

    @needs_posix_permissions
    def test_config_validate_on_an_unreadable_file_names_the_fix(self) -> None:
        config = write_current_config()
        config.chmod(0o000)
        try:
            result = CliRunner().invoke(pearlarr_cli, ["config", "validate"])
        finally:
            config.chmod(0o600)

        assert result.exit_code == 1
        assert result.stderr.startswith(f"Could not access {config} (")
        assert result.stderr.endswith(") - check permissions on it and the data directory\n")
        assert result.stdout == ""


class TestDataDirLine:
    """Every run states the resolved data directory on its opening line."""

    def test_run_single_logs_the_resolved_data_dir(self) -> None:
        # Virgin data dir: the run exits 1 writing the template, but the
        # pearlarr_started line (plain renderer, structured grammar) carries the
        # data_dir fact FIRST, before the config read fails.
        result = CliRunner().invoke(pearlarr_cli, ["run", "single"])
        assert result.exit_code == 1
        assert "Pearlarr started" in result.output
        assert f"data_dir={resolve_paths().data_dir}" in result.output
