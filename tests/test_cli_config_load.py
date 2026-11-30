# pyright: strict
# pyright: reportPrivateUsage=false
# A few tests reach private helpers. The repo already disables reportPrivateUsage
# for all of tests/, but the strict directive above re-enables it, so restore the
# repo's test policy here.
"""Tests for how a run loads its config, checked by what a user sees.

They cover the warnings the load gives (outdated variable names, unknown trackers, a config other users can read), its
last-resort handler, and the rewrite of an old-schema config after the load. A test calls `load_shared_config` or
`_rewrite_old_config` and reads the diagnostics a recording hub holds, or runs the real CLI through `CliRunner` and
reads its output, the log file, and the config it rewrites or leaves alone. `invoke_offline` runs the CLI with every
httpx request refused, so a run that gets past where it should stop fails instead of reaching the network.
"""

import os
from pathlib import Path

import pytest

from pearlarr.boot_flow import BootFlow
from pearlarr.bootstrap import _rewrite_old_config, load_shared_config
from pearlarr.config import AppConfig
from pearlarr.config_migrations import CONFIG_VERSION
from pearlarr.output import Diagnostic, Severity, current_hub
from pearlarr.paths import resolve_paths

from .cli_builders import (
    invoke_offline,
    needs_posix_permissions,
    plain_lines,
    run_scheduled_once,
    write_current_config,
    write_data_dir_config,
)
from .fakes import install_recording_hub


class TestOutdatedEnvNamesWarning:
    """A version 6 override variable name warns once per load, every run."""

    def test_old_names_warn_in_one_line(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recording = install_recording_hub()
        monkeypatch.setenv("PEARLARR_IMPORTS__WAIT_TIMEOUT", "7")
        monkeypatch.setenv("PEARLARR_ADVANCED__CACHE_TIME", "3")
        config = write_current_config()

        assert load_shared_config(str(config), BootFlow(), "") is not None

        (warning,) = [d for d in recording.of_type(Diagnostic) if d.severity is Severity.WARNING]
        assert warning.message == (
            "Outdated environment variables (they stop working in 1.7.0): "
            "PEARLARR_ADVANCED__CACHE_TIME is now PEARLARR_MAPPINGS__REFRESH_DAYS; "
            "PEARLARR_IMPORTS__WAIT_TIMEOUT is now PEARLARR_IMPORTS__DOWNLOAD_TIMEOUT"
        )


class TestUnknownTrackerWarning:
    """Unknown `seadex.trackers` values warn at load - they silently match nothing.

    Warn-not-reject: strict key validation already rejects unknown KEYS. An unknown
    VALUE is a typo that would quietly filter out every release from that tracker.
    """

    @staticmethod
    def _load(body: str) -> AppConfig | None:
        return load_shared_config(str(write_current_config(body)), BootFlow(), "")

    def test_unknown_value_warns_naming_it_and_the_vocabulary(self) -> None:
        recording = install_recording_hub()
        assert self._load("seadex:\n  trackers: [Nyaaa, Nyaa]\n") is not None

        warning = next(d for d in recording.of_type(Diagnostic) if d.severity is Severity.WARNING)
        assert "nyaaa" in warning.message  # the offender (casefolded, as matching sees it)
        assert "case-insensitive" in warning.message
        assert "animetosho" in warning.message  # the known vocabulary is enumerated
        assert "otherprivate" in warning.message  # including the seadex-only catch-alls

    def test_known_values_do_not_warn(self) -> None:
        recording = install_recording_hub()
        loaded = self._load("seadex:\n  trackers: [Nyaa, OtherPrivate]\n")

        assert loaded is not None
        assert loaded.seadex.trackers == {"nyaa", "otherprivate"}
        assert [d for d in recording.of_type(Diagnostic) if d.severity >= Severity.WARNING] == []

    def test_default_trackers_do_not_warn(self) -> None:
        recording = install_recording_hub()
        assert self._load("sonarr:\n  url: http://s\n") is not None
        assert [d for d in recording.of_type(Diagnostic) if d.severity >= Severity.WARNING] == []


class TestLooseConfigPermissions:
    """A config other users can read warns with the command that fixes it."""

    @needs_posix_permissions
    def test_a_world_readable_config_warns_with_the_fix(self) -> None:
        config = write_current_config()
        config.chmod(0o644)

        result = invoke_offline("run", "single")

        assert [line for line in plain_lines(result.stdout) if line.startswith("WARNING")] == [
            (
                f"WARNING [Pearlarr] Config file {config} is readable by other users and holds API keys - "
                f"tighten it with: chmod 600 {config} during=boot"
            )
        ]


class TestUnexpectedConfigErrorSkips:
    """`load_shared_config`'s last-resort handler: ERROR with traceback, then skip."""

    def test_unexpected_load_error_reports_and_skips(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # No file content reaches this handler (undecodable bytes are a YAMLError,
        # bad keys a ValidationError), so the "impossible" failure is injected.
        def boom(path: str) -> AppConfig:
            raise RuntimeError(f"config loader broke on {path}")

        monkeypatch.setattr(AppConfig, "load", boom)
        recording = install_recording_hub()
        config = str(tmp_path / "config.yml")

        assert load_shared_config(config, BootFlow(), " - will retry") is None

        (error,) = [d for d in recording.of_type(Diagnostic) if d.severity is Severity.ERROR]
        assert error.message == f"Could not load config {config} - skipping this run - will retry"
        assert error.trace is not None  # unexpected -> the traceback is kept


# The canonical v0-schema config body: old enough to trigger auto-migrate,
# used across TestConfigAutoMigrate and TestScheduledLifecycle.
_OLD_SCHEMA_CONFIG = "seadex:\n  private_releases: allow\nsonarr:\n  url: http://s\n  api_key: k\n"
# The same with no arr, so a run through the CLI stops at the selection, before any request.
_OLD_SCHEMA_NO_ARRS = "seadex:\n  private_releases: allow\n"


class TestConfigAutoMigrate:
    """An old-schema config is rewritten in place after the load, backup first.

    The console gets one terse line either way. The functional detail (what was
    converted) goes to the log file only. A file that cannot be
    rewritten falls back to the in-memory migration behind a short warning, and
    a dry run never writes at all.
    """

    @staticmethod
    def _load(config: Path) -> AppConfig:
        loaded = load_shared_config(str(config), BootFlow(), "")
        assert loaded is not None
        return loaded

    def test_an_old_schema_file_is_rewritten_with_a_backup(self) -> None:
        config = write_data_dir_config(_OLD_SCHEMA_NO_ARRS)

        result = invoke_offline("run", "single")

        rewritten = config.read_text(encoding="utf-8")
        assert f"config_version: {CONFIG_VERSION}" in rewritten
        assert "private_releases: warn" in rewritten
        assert Path(f"{config}.bak").read_text(encoding="utf-8") == _OLD_SCHEMA_NO_ARRS
        # One line about the schema and no warning about it (the spaces skip "old_schema" in this test's path).
        assert [line for line in plain_lines(result.stdout) if " schema " in line] == [
            (
                "INFO [Pearlarr] Config migrated to the current schema - previous file saved as "
                f"{config}.bak (details in the log) during=boot"
            )
        ]

    def test_a_scheduled_run_rewrites_an_old_schema_file_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Only a real run rewrites the file, so this is also what shows a scheduled run is no dry run.
        config = write_data_dir_config(_OLD_SCHEMA_NO_ARRS)

        run_scheduled_once(monkeypatch)

        assert f"config_version: {CONFIG_VERSION}" in config.read_text(encoding="utf-8")

    def test_the_conversion_detail_goes_to_the_file_log(self) -> None:
        write_data_dir_config(_OLD_SCHEMA_NO_ARRS)

        result = invoke_offline("run", "single")

        log_lines = plain_lines(Path(resolve_paths().log_dir, "Pearlarr.log").read_text(encoding="utf-8"))
        (detail,) = [
            line for line in log_lines if line.startswith(f"INFO [Pearlarr] Config schema v0 -> v{CONFIG_VERSION}: ")
        ]
        assert "'allow'" in detail  # the private_releases conversion
        assert "wait_mode" in detail  # the note-only default flip comes along
        # The console prints every other line of the log.
        assert plain_lines(result.stdout) == [line for line in log_lines if line != detail]

    def test_a_raised_log_level_drops_the_details_promise(self) -> None:
        # At --log-level warning the INFO detail line never reaches the file
        # log, so the console note must not point at it.
        recording = install_recording_hub()
        current_hub().set_level(int(Severity.WARNING))
        config = write_data_dir_config(_OLD_SCHEMA_CONFIG)

        _rewrite_old_config(str(config), self._load(config), dry_run=False)

        (notice,) = [d for d in recording.of_type(Diagnostic) if not d.file_only and d.severity is Severity.INFO]
        assert notice.message.endswith(".bak")
        assert "details in the log" not in notice.message

    def test_a_dry_run_leaves_the_file_alone_behind_a_note(self) -> None:
        config = write_data_dir_config(_OLD_SCHEMA_NO_ARRS)

        result = invoke_offline("run", "single", "--dry-run")

        assert config.read_text(encoding="utf-8") == _OLD_SCHEMA_NO_ARRS
        assert not os.path.exists(f"{config}.bak")
        assert [line for line in plain_lines(result.stdout) if " schema " in line] == [
            "INFO [Pearlarr] Config uses an older schema - left unchanged on a dry run during=boot"
        ]

    @needs_posix_permissions
    def test_an_unwritable_file_falls_back_in_memory_with_a_short_warning(self) -> None:
        recording = install_recording_hub()
        config = write_data_dir_config(_OLD_SCHEMA_CONFIG)
        loaded = self._load(config)
        config.parent.chmod(0o500)  # the temp-file create fails before anything is touched
        try:
            _rewrite_old_config(str(config), loaded, dry_run=False)
        finally:
            config.parent.chmod(0o755)

        assert config.read_text(encoding="utf-8") == _OLD_SCHEMA_CONFIG
        assert not Path(f"{config}.bak").exists()
        (warning,) = [d for d in recording.of_type(Diagnostic) if d.severity is Severity.WARNING and not d.file_only]
        assert warning.message == (
            f"Config {config} uses an older schema and could not be rewritten in place - "
            f"run pearlarr config migrate to update the file (a backup is kept)"
        )
        reason = next(d for d in recording.of_type(Diagnostic) if d.file_only and d.severity is Severity.WARNING)
        assert str(config) in reason.message
        assert "Permission denied" in reason.message

    def test_a_current_schema_file_is_left_alone(self) -> None:
        recording = install_recording_hub()
        body = f"config_version: {CONFIG_VERSION}\nsonarr:\n  url: http://s\n  api_key: k\n"
        config = write_data_dir_config(body)

        _rewrite_old_config(str(config), self._load(config), dry_run=False)

        assert config.read_text(encoding="utf-8") == body
        assert not Path(f"{config}.bak").exists()
        assert recording.of_type(Diagnostic) == []
