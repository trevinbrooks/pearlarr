# pyright: strict
"""Tests for the logging bridge (`output.bridge`) + the real-renderer wiring.

Pin the adoption table (WARNING+ visible. Sub-WARNING below the configured
level never constructed, either party. First-party at-level sub-WARNING
visible on every renderer - the rich handler stands down while a bridge is
installed. Third-party at-level sub-WARNING file_only unless
configured DEBUG), the root-logger gate `setup_logger` opens for the bridge,
construct-never-mutate (caplog safety), warnings capture,
idempotent install surviving `setup_logger` rebuilds, the per-thread
reentrancy downgrade, and the full stack over the REAL renderers: one console
render + one structured file line per record. The motivating scenario - a
plain WARNING fired between boot steps - is pinned end-to-end through the real
boot flow, bridge, hub and renderer.
"""

import logging
import sqlite3
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import override

import pytest

from pearlarr.config import LogFormat
from pearlarr.log import LOG_NAME, apply_log_level, setup_logger
from pearlarr.output import (
    Diagnostic,
    Event,
    FileLogRenderer,
    HubBridgeHandler,
    OutputHub,
    Renderer,
    RichRenderer,
    ScheduledRunStarted,
    Severity,
    emit_to_hub,
    install_bridge,
    install_hub,
    is_first_party,
)

from .fakes import RecordingRenderer, TtyStringIO, plain_lines

# Installing the bridge turns the app logger's propagation off. `app_logger` puts it back after each test.
pytestmark = pytest.mark.usefixtures("app_logger")

# A library's logger under a name of this file's own. Like a real library's, it has no level of its own.
_LIBRARY = "bridge_test_library"
# A child of the app logger, as `arr_categories`, `arr_http` and `cache` log through.
_CATEGORIES = f"{LOG_NAME}.arr_categories"

# Real lines: httpx's request line at INFO, httpcore's connect line at DEBUG, urllib3's full pool at WARNING.
_REQUEST_LINE = 'HTTP Request: GET http://sonarr.example:8989/api/v3/series "HTTP/1.1 200 OK"'
_CONNECT_LINE = (
    "connect_tcp.started host='sonarr.example' port=8989 local_address=None timeout=30.0 socket_options=None"
)
_POOL_FULL_LINE = "Connection pool is full, discarding connection: sonarr.example. Connection pool size: 10"
# Two of our debug lines: one from the app logger, one from `arr_categories`.
_RESCAN_LINE = "Asked Sonarr to rescan its downloads"
_NO_CLIENT_LINE = "Sonarr defines no enabled qBittorrent download client - blank categories stay blank"


def _start_run(hub: OutputHub, level: str, console_format: LogFormat = "plain") -> None:
    """Wire logging as a run does: the hub and the bridge once a process, then the run's own setup."""

    install_hub(hub)
    install_bridge()
    _begin_run(hub, level, console_format)


def _begin_run(hub: OutputHub, level: str, console_format: LogFormat) -> None:
    """What each run does: set the logger up at the run's level, then hand the logger's level to the hub."""

    logger = setup_logger(log_level=level, console_format=console_format)
    hub.begin_run(console_format=console_format, level=logger.level)


# --- which lines the hub gets ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Logged:
    """A line logged in a run at `run_level`, through the logger named `logger`, at `level`."""

    run_level: str
    logger: str
    level: int


# The bridge goes by a line's level and logger, never its words, so the table logs one line throughout.
_TABLE_LINE = "checking the download client"


class TestWhichLinesTheHubGets:
    """A warning or worse is shown, whoever logs it.

    At or above the run's level our lines are shown, and a library's info and debug lines go to the log file only
    unless the run is at DEBUG. Below the run's level the hub gets nothing. Our own lines are all debug lines, so they
    reach the bridge only in a run at DEBUG.
    """

    @pytest.mark.parametrize(
        ("logged", "hub_gets"),
        [
            pytest.param(
                _Logged("INFO", _LIBRARY, logging.INFO),
                Diagnostic(severity=Severity.INFO, message=_TABLE_LINE, origin=_LIBRARY, file_only=True),
                id="info-run-library-info-file-only",
            ),
            pytest.param(
                _Logged("INFO", _LIBRARY, logging.WARNING),
                Diagnostic(severity=Severity.WARNING, message=_TABLE_LINE, origin=_LIBRARY),
                id="info-run-library-warning-shown",
            ),
            pytest.param(
                _Logged("INFO", _LIBRARY, logging.ERROR),
                Diagnostic(severity=Severity.ERROR, message=_TABLE_LINE, origin=_LIBRARY),
                id="info-run-library-error-shown",
            ),
            pytest.param(
                _Logged("INFO", _LIBRARY, logging.CRITICAL),
                Diagnostic(severity=Severity.CRITICAL, message=_TABLE_LINE, origin=_LIBRARY),
                id="info-run-library-critical-shown",
            ),
            pytest.param(
                _Logged("DEBUG", _LIBRARY, logging.DEBUG),
                Diagnostic(severity=Severity.DEBUG, message=_TABLE_LINE, origin=_LIBRARY),
                id="debug-run-library-debug-shown",
            ),
            pytest.param(
                _Logged("DEBUG", _LIBRARY, logging.INFO),
                Diagnostic(severity=Severity.INFO, message=_TABLE_LINE, origin=_LIBRARY),
                id="debug-run-library-info-shown",
            ),
            pytest.param(
                _Logged("DEBUG", LOG_NAME, logging.DEBUG),
                Diagnostic(severity=Severity.DEBUG, message=_TABLE_LINE, origin=LOG_NAME),
                id="debug-run-our-debug-shown",
            ),
        ],
    )
    def test_a_line_is_shown_or_kept_for_the_file_by_its_level_and_logger(
        self, logged: _Logged, hub_gets: Diagnostic
    ) -> None:
        recorder = RecordingRenderer()
        _start_run(OutputHub([recorder]), logged.run_level)

        logging.getLogger(logged.logger).log(logged.level, _TABLE_LINE)

        assert recorder.of_type(Diagnostic) == [hub_gets]

    def test_a_line_below_the_runs_level_is_dropped_though_its_library_set_a_lower_level(self) -> None:
        """A logger with no level of its own never makes a line below the run's level, so the bridge never sees it.

        A library that set its own lower level is the one way such a line reaches the bridge.
        """

        recorder = RecordingRenderer()
        _start_run(OutputHub([recorder]), "INFO")
        library = logging.getLogger("bridge_test_library_with_its_own_level")
        library.setLevel(logging.DEBUG)

        library.debug(_CONNECT_LINE)

        assert recorder.of_type(Diagnostic) == []

    def test_a_python_warning_arrives_as_a_line_of_py_warnings(self) -> None:
        recorder = RecordingRenderer()
        _start_run(OutputHub([recorder]), "INFO")

        with warnings.catch_warnings():
            # The suite turns warnings into errors. A run lets them through.
            warnings.simplefilter("always")
            warnings.warn("The 'app' shortcut is now deprecated.", DeprecationWarning, stacklevel=1)

        (diagnostic,) = recorder.of_type(Diagnostic)
        assert diagnostic.origin == "py.warnings"
        assert "DeprecationWarning: The 'app' shortcut is now deprecated." in diagnostic.message


# --- what a line carries ---------------------------------------------------------------


class TestReadingALine:
    """The hub gets a line's message with its arguments filled in, its logger's name and its traceback.

    Reading it changes nothing for the code that logged it.
    """

    def test_a_line_logged_with_an_exception_carries_its_traceback(self) -> None:
        recorder = RecordingRenderer()
        _start_run(OutputHub([recorder]), "DEBUG")

        try:
            raise sqlite3.OperationalError("database or disk is full")
        except sqlite3.OperationalError:
            logging.getLogger(LOG_NAME).debug("Mappings database rebuild cause:", exc_info=True)

        (diagnostic,) = recorder.of_type(Diagnostic)
        assert diagnostic.trace is not None
        assert diagnostic.trace.plain.splitlines()[-1] == "sqlite3.OperationalError: database or disk is full"

    def test_reading_a_line_leaves_its_record_as_it_was(self) -> None:
        """Every other handler on the logger reads the same record, so the bridge only reads it.

        The record is built by hand so the test holds it before and after.
        """

        recorder = RecordingRenderer()
        install_hub(OutputHub([recorder]))
        record = logging.LogRecord(
            _LIBRARY,
            logging.WARNING,
            __file__,
            1,
            "Connection pool is full, discarding connection: %s. Connection pool size: %s",
            ("sonarr.example", 10),
            None,
        )
        before = dict(record.__dict__)

        HubBridgeHandler().handle(record)

        assert record.__dict__ == before
        assert recorder.of_type(Diagnostic) == [
            Diagnostic(severity=Severity.WARNING, message=_POOL_FULL_LINE, origin=_LIBRARY)
        ]

    def test_a_line_whose_message_cant_be_made_doesnt_break_the_code_that_logged_it(self) -> None:
        """A library's own bug: a word where its format wants a number.

        The record goes to the bridge directly: logged for real, pytest's own handler on the root logger would raise
        on it first.
        """

        recorder = RecordingRenderer()
        install_hub(OutputHub([recorder]))
        record = logging.LogRecord(_LIBRARY, logging.WARNING, __file__, 1, "%d items", ("many",), None)

        HubBridgeHandler().handle(record)

        assert recorder.of_type(Diagnostic) == []


# --- a line logged while the hub is busy ------------------------------------------------


class _LogsWhileRendering(Renderer):
    """A renderer that calls into a library which logs a warning as it renders an event."""

    @override
    def handle(self, event: Event, when: float) -> None:
        # Not on a Diagnostic, so the warning it logs doesn't set it off again.
        if not isinstance(event, Diagnostic):
            logging.getLogger(_LIBRARY).warning(_POOL_FULL_LINE)

    @override
    def begin_run(self) -> None:
        pass

    @override
    def set_level(self, level: int) -> None:
        pass

    @override
    def close(self) -> None:
        pass


def test_a_line_logged_while_the_hub_hands_out_an_event_goes_to_the_file_only() -> None:
    recorder = RecordingRenderer()
    _start_run(OutputHub([recorder, _LogsWhileRendering()]), "INFO")

    emit_to_hub(ScheduledRunStarted(number=2))

    assert recorder.of_type(Diagnostic) == [
        Diagnostic(severity=Severity.WARNING, message=_POOL_FULL_LINE, origin=_LIBRARY, file_only=True)
    ]


# --- whose line it is -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("logger", "ours"),
    [
        pytest.param(LOG_NAME, True, id="the-app-logger"),
        pytest.param(_CATEGORIES, True, id="a-child-of-the-app-logger"),
        pytest.param("httpx", False, id="a-library"),
        pytest.param(f"{LOG_NAME}x", False, id="a-name-that-only-begins-with-ours"),
    ],
)
def test_a_line_is_ours_when_it_comes_from_the_app_logger_or_a_child_of_it(logger: str, ours: bool) -> None:
    assert is_first_party(logger) is ours


# --- what the console and the log file end up with --------------------------------------


def _terminal(monkeypatch: pytest.MonkeyPatch) -> TtyStringIO:
    """Standard output as a terminal the test can read, from here on in the test."""

    stream = TtyStringIO()
    monkeypatch.setattr(sys, "stdout", stream)
    # Windows CI has no VT console, the fake terminal plays a modern one.
    monkeypatch.setattr("rich.console.detect_legacy_windows", lambda: False)
    return stream


def _start_terminal_run(level: str, log_dir: Path) -> OutputHub:
    """A run on a terminal, with its log file in `log_dir`."""

    hub = OutputHub([FileLogRenderer(str(log_dir))], console=RichRenderer())
    _start_run(hub, level, "rich")
    return hub


def _file_lines(log_dir: Path) -> list[str]:
    """The log file's lines without their timestamps. The renderer flushes every line, so the file is current."""

    text = (log_dir / f"{LOG_NAME}.log").read_text(encoding="utf-8")
    return [line.split(" ", 2)[2] for line in text.splitlines()]


class TestTheConsoleAndTheLogFile:
    """What a run on a terminal ends up with, through the real console and log file renderers."""

    def test_our_debug_line_at_debug_shows_once_on_the_console_and_once_in_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        terminal = _terminal(monkeypatch)
        _start_terminal_run("DEBUG", tmp_path)

        logging.getLogger(LOG_NAME).debug(_RESCAN_LINE)

        assert plain_lines(terminal) == [_RESCAN_LINE]
        assert _file_lines(tmp_path) == [f"DEBUG [Pearlarr] {_RESCAN_LINE}"]

    def test_a_librarys_warning_shows_once_under_its_name_and_once_in_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        terminal = _terminal(monkeypatch)
        _start_terminal_run("INFO", tmp_path)

        logging.getLogger(_LIBRARY).warning(_POOL_FULL_LINE)

        assert plain_lines(terminal) == [f"⚠ {_LIBRARY}: {_POOL_FULL_LINE}"]
        assert _file_lines(tmp_path) == [f"WARNING [{_LIBRARY}] {_POOL_FULL_LINE}"]

    def test_a_librarys_info_line_at_info_goes_to_the_file_and_not_the_console(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        terminal = _terminal(monkeypatch)
        _start_terminal_run("INFO", tmp_path)

        logging.getLogger(_LIBRARY).info(_REQUEST_LINE)

        assert plain_lines(terminal) == []
        assert _file_lines(tmp_path) == [f"INFO [{_LIBRARY}] {_REQUEST_LINE}"]

    def test_the_configs_level_reaches_every_line_once_the_config_is_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run starts at INFO and takes the config's level once it has read the config."""

        terminal = _terminal(monkeypatch)
        _start_terminal_run("INFO", tmp_path)
        apply_log_level(logging.getLogger(LOG_NAME), "DEBUG")

        logging.getLogger(_CATEGORIES).debug(_NO_CLIENT_LINE)
        logging.getLogger(_LIBRARY).debug(_CONNECT_LINE)

        assert plain_lines(terminal) == [_NO_CLIENT_LINE, f"{_LIBRARY}: {_CONNECT_LINE}"]
        assert _file_lines(tmp_path) == [
            f"DEBUG [{_CATEGORIES}] {_NO_CLIENT_LINE}",
            f"DEBUG [{_LIBRARY}] {_CONNECT_LINE}",
        ]

    def test_a_second_run_shows_its_lines_on_its_own_console(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Scheduled mode sets the logger up again for every run and installs the bridge once."""

        first_terminal = _terminal(monkeypatch)
        hub = _start_terminal_run("DEBUG", tmp_path)
        second_terminal = _terminal(monkeypatch)
        _begin_run(hub, "DEBUG", "rich")

        logging.getLogger(LOG_NAME).debug(_RESCAN_LINE)

        assert plain_lines(first_terminal) == []
        assert plain_lines(second_terminal) == [_RESCAN_LINE]


# --- the bridge installed twice ----------------------------------------------------------


def test_installing_the_bridge_again_still_hands_each_line_over_once() -> None:
    """Calling a run command twice in one process installs the hub and the bridge twice."""

    _start_run(OutputHub([RecordingRenderer()]), "DEBUG")
    recorder = RecordingRenderer()
    _start_run(OutputHub([recorder]), "DEBUG")

    logging.getLogger(LOG_NAME).debug(_RESCAN_LINE)
    logging.getLogger(_LIBRARY).debug(_CONNECT_LINE)

    assert recorder.of_type(Diagnostic) == [
        Diagnostic(severity=Severity.DEBUG, message=_RESCAN_LINE, origin=LOG_NAME),
        Diagnostic(severity=Severity.DEBUG, message=_CONNECT_LINE, origin=_LIBRARY),
    ]
