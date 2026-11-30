# pyright: strict
# pyright: reportPrivateUsage=false
# A few tests reach private helpers. The repo already disables reportPrivateUsage
# for all of tests/, but the strict directive above re-enables it, so restore the
# repo's test policy here.
"""Tests for the Pearlarr CLI commands, checked by what a user sees.

Most tests run the real CLI through `CliRunner` and read its exit code, its stdout and stderr, the log file, and the
files it writes or leaves alone. `invoke_offline` runs the CLI with every httpx request refused, so a run that gets
past where it should stop fails instead of reaching the network.
"""

import os
import signal
import ssl
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import NoReturn

import pytest
import truststore
import typer
from typer.testing import CliRunner

from pearlarr.cli import _handle_sigterm, pearlarr_cli
from pearlarr.log import LOG_NAME
from pearlarr.output import Diagnostic, Severity
from pearlarr.paths import resolve_paths

from .cli_builders import SKIP_NOTES, invoke_offline, plain_lines, run_scheduled_once, write_current_config
from .fakes import install_recording_hub


class TestVersionAndHelp:
    """`--version`, `-h`, and a bare subcommand group all succeed instead of erroring.

    The flag prints the package version, `-h` aliases `--help`, and the bare group falls back to its help text.
    """

    def test_version_flag_prints_the_package_version(self) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["--version"])
        assert result.exit_code == 0
        assert result.output.startswith("pearlarr ")

    def test_short_help_alias_works(self) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["-h"])
        assert result.exit_code == 0
        assert "Usage" in result.output

    def test_bare_group_shows_its_help(self) -> None:
        # no_args_is_help: a bare `pearlarr run` teaches instead of erroring opaquely.
        result = CliRunner().invoke(pearlarr_cli, ["run"])
        assert "scheduled" in result.output
        assert "single" in result.output


class _SignalRecorder:
    """A fake `signal.signal` that records each registration."""

    def __init__(self) -> None:
        self.registered: list[tuple[int, object]] = []

    def __call__(self, signum: int, handler: object) -> None:
        self.registered.append((signum, handler))


class TestScheduledLifecycle:
    """Around a run: the scheduled loop's lines and retry, log retention, SIGTERM and the help."""

    def test_invalid_config_still_skips_and_retries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Only the missing file exits: an invalid config is likely mid-edit, so
        # the loop reports it, skips the run and sleeps until the next one.
        config = write_current_config("sonar:\n  url: x\n")

        result, slept = run_scheduled_once(monkeypatch)

        assert [line for line in plain_lines(result.stdout) if line.startswith("ERROR")] == [
            (
                f"ERROR [Pearlarr] Invalid configuration in {config}:\\n  - sonar: unknown key\\n"
                "Fix the listed keys and re-run - skipping this run - will retry in 6h (Ctrl-C to stop) during=boot"
            )
        ]
        assert slept == [6 * 3600]

    def test_a_run_deletes_log_backups_older_than_the_retention(self) -> None:
        write_current_config("advanced:\n  log_retention_days: 3\n")
        logs = Path(resolve_paths().log_dir)
        logs.mkdir()
        now = time.time()
        for name, days_old in [("Pearlarr.log.five-days-old", 5), ("Pearlarr.log.one-day-old", 1)]:
            backup = logs / name
            backup.write_text("an earlier run\n", encoding="utf-8")
            os.utime(backup, (now - days_old * 86400, now - days_old * 86400))

        invoke_offline("run", "single")

        assert sorted(path.name for path in logs.glob("Pearlarr.log.*")) == ["Pearlarr.log.one-day-old"]

    def test_sigterm_handler_emits_the_hub_notice_and_exits_zero(self) -> None:
        # Call the handler directly - never deliver a real signal in-process.
        recording = install_recording_hub()
        with pytest.raises(SystemExit) as excinfo:
            _handle_sigterm(signal.SIGTERM, None)

        assert excinfo.value.code == 0
        (note,) = recording.of_type(Diagnostic)
        assert note.severity is Severity.INFO
        assert note.message == "Received SIGTERM - exiting"
        assert note.origin == LOG_NAME

    def test_sigterm_handler_ignores_a_repeat_signal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorder = _SignalRecorder()
        monkeypatch.setattr(signal, "signal", recorder)

        with pytest.raises(SystemExit):
            _handle_sigterm(signal.SIGTERM, None)

        assert recorder.registered == [(signal.SIGTERM, signal.SIG_IGN)]

    def test_a_scheduled_run_states_its_number_and_the_next_run_time(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The number opens this run's log file, not the last run's.
        write_current_config()
        before = datetime.now().astimezone()

        run_scheduled_once(monkeypatch)

        lines = plain_lines(Path(resolve_paths().log_dir, "Pearlarr.log").read_text(encoding="utf-8"))
        assert lines[0] == "INFO [run] scheduled run started number=1"
        prefix = "INFO [run] next run scheduled at="
        assert lines[-1].startswith(prefix)
        next_run = datetime.fromisoformat(lines[-1].removeprefix(prefix))
        assert next_run.tzinfo is not None  # the time carries its UTC offset
        assert abs((next_run - (before + timedelta(hours=6))).total_seconds()) < 60

    def test_a_scheduled_run_asks_for_every_arr(self, monkeypatch: pytest.MonkeyPatch) -> None:
        write_current_config()

        result, _ = run_scheduled_once(monkeypatch)

        assert [line for line in plain_lines(result.stdout) if "not configured - not run" in line] == SKIP_NOTES

    @pytest.mark.parametrize("command", ["single", "scheduled"])
    def test_the_run_commands_register_the_sigterm_handler_before_the_run(
        self, command: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = _SignalRecorder()
        monkeypatch.setattr(signal, "signal", recorder)
        at_the_run: list[tuple[int, object]] = []

        def run_arrs(*args: object, **kwargs: object) -> NoReturn:
            at_the_run.extend(recorder.registered)
            raise typer.Exit(1)  # both commands stop here, as on a missing config

        monkeypatch.setattr("pearlarr.bootstrap.run_arrs", run_arrs)

        CliRunner().invoke(pearlarr_cli, ["run", command])

        assert at_the_run == [(signal.SIGTERM, _handle_sigterm)]

    def test_scheduled_help_names_the_bare_metal_fallback(self) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["run", "scheduled", "--help"])
        assert result.exit_code == 0
        assert "bare-metal" in result.output


_INTERVAL_2_5 = "schedule:\n  interval_hours: 2.5\n"
_INTERVAL_INVALID = "schedule:\n  interval_hours: -1\n"  # fails validation


class TestScheduleHours:
    """How long the loop sleeps: a valid SCHEDULE_TIME (deprecated) > schedule.interval_hours > 6.

    A bad SCHEDULE_TIME is named along with the hours actually used. A config
    that won't load falls back to 6 without a warning of its own (the load reports it).
    """

    @pytest.mark.parametrize(
        ("schedule_time", "body", "hours", "warnings"),
        [
            pytest.param(None, "", 6, [], id="default"),
            pytest.param(None, _INTERVAL_2_5, 2.5, [], id="config"),
            pytest.param(
                "0.5",
                _INTERVAL_2_5,
                0.5,
                ["WARNING [Pearlarr] SCHEDULE_TIME is deprecated - set schedule.interval_hours in the config instead"],
                id="env-wins",
            ),
            *(
                pytest.param(
                    raw,
                    _INTERVAL_2_5,
                    2.5,
                    [f"WARNING [Pearlarr] Invalid SCHEDULE_TIME {raw!r} - using 2.5 hours"],
                    id=f"bad-env-{raw}",
                )
                for raw in ["banana", "0", "-3", "inf"]
            ),
            pytest.param(
                "banana",
                _INTERVAL_INVALID,
                6,
                ["WARNING [Pearlarr] Invalid SCHEDULE_TIME 'banana' - using 6 hours"],
                id="bad-env-bad-config",
            ),
            pytest.param(None, _INTERVAL_INVALID, 6, [], id="invalid-config"),
            pytest.param(None, "schedule: [unclosed\n", 6, [], id="malformed-config"),
        ],
    )
    def test_the_loop_sleeps_for_the_interval_that_wins(
        self,
        schedule_time: str | None,
        body: str,
        hours: float,
        warnings: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        write_current_config(body)

        result, slept = run_scheduled_once(monkeypatch, schedule_time=schedule_time)

        assert slept == [hours * 3600]
        assert [line for line in plain_lines(result.stdout) if line.startswith("WARNING")] == warnings


def test_commands_verify_tls_against_the_os_trust_store() -> None:
    """The root callback swaps `ssl.SSLContext` for truststore's OS-backed one, before any HTTP client builds a context."""

    truststore.extract_from_ssl()  # an earlier command in this process already swapped it in
    try:
        assert CliRunner().invoke(pearlarr_cli, ["paths"]).exit_code == 0
        assert ssl.SSLContext is truststore.SSLContext
    finally:
        truststore.extract_from_ssl()
