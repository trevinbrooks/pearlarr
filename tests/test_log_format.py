# pyright: strict
"""Tests for the logger setup in `pearlarr/log.py`.

A run sets its logger up after the hub and the bridge are installed, with a level name the flag or the config
has checked and a console format `cli.py` has decided. The first three classes hold what the setup gives that
run, and the last holds the code no run takes. What a level lets through to the hub is in
`tests/test_output_bridge.py`, and how a badge line reads is in `tests/test_output_rich_renderer.py`.
"""

import io
import logging
import sys

import pytest
from rich.console import Console

from pearlarr.config import LogFormat
from pearlarr.console_features import console_of
from pearlarr.log import LOG_NAME, RichConsoleHandler, apply_log_level, resolve_console_format, setup_logger
from pearlarr.output import Diagnostic, Severity, install_bridge

from .fakes import AsciiStringIO, TtyStringIO, install_recording_hub, strip_ansi

# `setup_logger` works on the app logger itself. The fixture puts back what it changes.
pytestmark = pytest.mark.usefixtures("app_logger")


class TestTheConsoleTheViewsDrawOn:
    """The boot and wait views draw on the console the logger carries, so only a rich run has one."""

    def test_a_rich_run_has_one_on_stdout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stdout = io.StringIO()
        monkeypatch.setattr(sys, "stdout", stdout)

        console = console_of(setup_logger("INFO", "rich"))

        assert console is not None
        assert console.file is stdout

    @pytest.mark.parametrize("console_format", ["plain", "json"])
    def test_a_plain_or_json_run_has_none(self, console_format: LogFormat) -> None:
        assert console_of(setup_logger("INFO", console_format)) is None

    def test_a_scheduled_run_drops_the_console_of_the_run_before(self) -> None:
        # Scheduled mode sets the logger up again for every run, with the format the config names by then.
        setup_logger("INFO", "rich")

        assert console_of(setup_logger("INFO", "plain")) is None


class TestTheLevel:
    """The level the app logger is at: the one named at setup, then the config's once it's read."""

    @pytest.mark.parametrize(
        ("name", "level"),
        [
            ("DEBUG", logging.DEBUG),
            ("INFO", logging.INFO),
            ("WARNING", logging.WARNING),
            ("ERROR", logging.ERROR),
            ("CRITICAL", logging.CRITICAL),
        ],
    )
    def test_each_level_name_sets_its_own_level(self, name: str, level: int) -> None:
        assert setup_logger(name, "plain").level == level

    def test_the_configs_level_replaces_the_one_from_setup(self) -> None:
        logger = setup_logger("INFO", "plain")

        apply_log_level(logger, "DEBUG")

        assert logger.level == logging.DEBUG


class TestTheFormatAutoStandsFor:
    """`auto` is rich on a terminal and plain anywhere else. A format the config names is taken as named."""

    @pytest.mark.parametrize(
        ("configured", "on_a_terminal", "resolved"),
        [
            pytest.param("auto", True, "rich", id="auto-on-a-terminal"),
            pytest.param("auto", False, "plain", id="auto-into-a-pipe-or-a-file"),
            pytest.param("plain", True, "plain", id="plain-on-a-terminal"),
            pytest.param("json", True, "json", id="json-on-a-terminal"),
            pytest.param("rich", False, "rich", id="rich-into-a-pipe-or-a-file"),
        ],
    )
    def test_only_auto_asks_where_stdout_goes(
        self, monkeypatch: pytest.MonkeyPatch, configured: LogFormat, on_a_terminal: bool, resolved: LogFormat
    ) -> None:
        monkeypatch.setattr(sys, "stdout", TtyStringIO() if on_a_terminal else io.StringIO())

        assert resolve_console_format(configured) == resolved


def _handler_writing_to(stream: io.StringIO) -> logging.Logger:
    """A DEBUG logger whose only handler is a rich console handler over `stream`."""

    logger = logging.getLogger("log-format-handler")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    logger.addHandler(RichConsoleHandler(Console(file=stream, legacy_windows=False, width=200)))
    return logger


class TestWhatNoRunReaches:
    """What the code does outside a run.

    A run installs the bridge before it sets the logger up and never takes it out, so the rich console handler
    stands down for every record and its threshold gates nothing. `cli.py` also decides `auto` before the setup
    sees a format, and the flag and the config both refuse a level name the setup doesn't know.
    """

    def test_with_no_bridge_the_handler_prints_a_warning_behind_its_glyph(self) -> None:
        stream = io.StringIO()

        _handler_writing_to(stream).warning("watch out")

        assert strip_ansi(stream.getvalue()) == "⚠ watch out\n"

    def test_with_no_bridge_a_console_that_cant_encode_the_glyph_gets_the_word(self) -> None:
        stream = AsciiStringIO()

        _handler_writing_to(stream).warning("watch out")

        assert strip_ansi(stream.getvalue()) == "WARNING  watch out\n"

    def test_with_no_bridge_an_info_line_prints_bare(self) -> None:
        stream = io.StringIO()

        _handler_writing_to(stream).info("checking Frieren")

        assert stream.getvalue() == "checking Frieren\n"

    def test_with_no_bridge_a_failure_prints_its_traceback_without_the_frames_locals(self) -> None:
        stream = io.StringIO()
        logger = _handler_writing_to(stream)
        secret = "hun" + "ter2"  # split, so the source line the traceback shows doesn't spell it

        try:
            held = secret
            raise ValueError(f"qbit exploded holding {len(held)} secret bytes")
        except ValueError:
            logger.debug("boom", exc_info=True)

        printed = strip_ansi(stream.getvalue())
        assert "Traceback" in printed
        assert "ValueError" in printed
        assert "qbit exploded" in printed
        assert secret not in printed

    def test_the_handlers_threshold_follows_the_level_down_to_debug_and_stops_at_info_going_up(self) -> None:
        logger = setup_logger("INFO", "rich")
        (handler,) = [h for h in logger.handlers if isinstance(h, RichConsoleHandler)]

        apply_log_level(logger, "ERROR")
        assert handler.level == logging.INFO

        apply_log_level(logger, "DEBUG")
        assert handler.level == logging.DEBUG

    def test_the_setup_decides_auto_for_a_caller_that_hasnt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "stdout", TtyStringIO())

        assert console_of(setup_logger("INFO", "auto")) is not None

    def test_a_level_name_the_setup_doesnt_know_means_info_and_a_complaint(self) -> None:
        # The hub and the bridge first, as in a run, so the complaint goes where a run's lines go.
        recording = install_recording_hub()
        install_bridge()

        logger = setup_logger("VERBOSE", "plain")

        assert (logger.level, recording.events) == (
            logging.INFO,
            [
                Diagnostic(
                    severity=Severity.CRITICAL,
                    message="Invalid log level 'VERBOSE' - defaulting to 'INFO'",
                    origin=LOG_NAME,
                ),
            ],
        )
