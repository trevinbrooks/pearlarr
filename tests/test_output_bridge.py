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
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import override

import pytest

from pearlarr.boot_flow import BootFlow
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
    attributed_message,
    current_hub,
    emit_to_hub,
    install_bridge,
    install_hub,
    is_first_party,
    uninstall_bridge,
    uninstall_hub,
)

from .fakes import RecordingRenderer, TtyStringIO, strip_ansi

# Installing the bridge turns the app logger's propagation off. `app_logger` puts it back after each test.
pytestmark = pytest.mark.usefixtures("app_logger")

# A library's logger under a name of this file's own. Like a real library's, it has no level of its own.
_LIBRARY = "bridge_test_library"

# Real lines: httpcore's connect line at DEBUG, urllib3's full pool at WARNING.
_CONNECT_LINE = (
    "connect_tcp.started host='sonarr.example' port=8989 local_address=None timeout=30.0 socket_options=None"
)
_POOL_FULL_LINE = "Connection pool is full, discarding connection: sonarr.example. Connection pool size: 10"


def _start_run(hub: OutputHub, level: str, console_format: LogFormat = "plain") -> None:
    """Wire logging as a run does: the hub and the bridge once a process, then the run's own setup."""

    install_hub(hub)
    install_bridge()
    _begin_run(hub, level, console_format)


def _begin_run(hub: OutputHub, level: str, console_format: LogFormat) -> None:
    """What each run does: set the logger up at the run's level, then hand the logger's level to the hub."""

    logger = setup_logger(log_level=level, console_format=console_format)
    hub.begin_run(console_format=console_format, level=logger.level)


def _third_party(name: str, level: int = logging.DEBUG) -> logging.Logger:
    """A propagating fake of a library logger (fresh handlers, own level)."""

    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(level)
    logger.propagate = True
    return logger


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


# --- install lifecycle ----------------------------------------------------------------


class TestInstall:
    """Pins the bridge's install lifecycle: idempotent re-install, `setup_logger` rebuild survival, clean uninstall."""

    def test_install_is_idempotent(self, app_logger: logging.Logger) -> None:
        first = install_bridge()
        second = install_bridge()
        try:
            root_bridges = [h for h in logging.getLogger().handlers if isinstance(h, HubBridgeHandler)]
            app_bridges = [h for h in app_logger.handlers if isinstance(h, HubBridgeHandler)]
            assert root_bridges == [second]
            assert app_bridges == [second]
            assert first is not second  # replaced, never doubled
        finally:
            uninstall_bridge()

    def test_setup_logger_rebuilds_preserve_the_bridge(self, app_logger: logging.Logger) -> None:
        """Scheduled mode re-runs `setup_logger` per run.

        The bridge must survive the handler teardown with its identity
        intact (installed once, S3).
        """

        del app_logger
        bridge = install_bridge()
        try:
            for _ in range(2):
                logger = setup_logger(log_level="INFO", console_format="plain")
                bridges = [h for h in logger.handlers if isinstance(h, HubBridgeHandler)]
                assert bridges == [bridge]
        finally:
            uninstall_bridge()

    def test_uninstall_detaches_from_both_loggers(self, app_logger: logging.Logger) -> None:
        install_bridge()

        uninstall_bridge()

        assert not any(isinstance(h, HubBridgeHandler) for h in logging.getLogger().handlers)
        assert not any(isinstance(h, HubBridgeHandler) for h in app_logger.handlers)


# --- origin helpers ---------------------------------------------------------------


class TestOriginHelpers:
    """Pins the origin helpers: first-party detection by logger name and third-party message attribution."""

    def test_first_party_is_the_app_logger_and_its_children(self) -> None:
        assert is_first_party(LOG_NAME)
        assert is_first_party(f"{LOG_NAME}.child")
        assert not is_first_party("httpx")
        assert not is_first_party(f"{LOG_NAME}x")  # a prefix, not a child

    def test_third_party_messages_carry_their_origin(self) -> None:
        ours = Diagnostic(severity=Severity.WARNING, message="m", origin=LOG_NAME)
        theirs = Diagnostic(severity=Severity.WARNING, message="m", origin="httpx")
        assert attributed_message(ours) == "m"
        assert attributed_message(theirs) == "httpx: m"


# --- the full stack: once on console, once in the structured file ----------------------


def _console_text(stream: TtyStringIO) -> str:
    return strip_ansi(stream.getvalue())


def _file_text(log_file: Path) -> str:
    # The FileLogRenderer flushes per line, so the file is current after every emit.
    return log_file.read_text(encoding="utf-8")


@contextmanager
def _production_stack(
    log_level: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[logging.Logger, TtyStringIO, Path]]:
    """The real production wiring under `rich`, at `log_level` on logger AND hub.

    The hub (`FileLogRenderer` first) and bridge install BEFORE `setup_logger`
    builds the rich console over a fake TTY. `apply_log_level` then lands the
    level on every renderer, as bootstrap does.
    """

    stream = TtyStringIO()
    monkeypatch.setattr(sys, "stdout", stream)
    # Windows CI has no VT console, the fake TTY plays a modern terminal.
    monkeypatch.setattr("rich.console.detect_legacy_windows", lambda: False)
    hub = OutputHub([FileLogRenderer(str(tmp_path / "logs"))], console=RichRenderer())
    install_hub(hub)
    install_bridge()
    logger = setup_logger(log_level=log_level, console_format="rich")
    apply_log_level(logger, log_level)
    try:
        yield logger, stream, tmp_path / "logs" / "Pearlarr.log"
    finally:
        uninstall_bridge()
        uninstall_hub()


@pytest.fixture
def full_stack(
    app_logger: logging.Logger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[logging.Logger, TtyStringIO, Path]]:
    """The production stack at the default INFO config (`_production_stack`)."""

    del app_logger  # isolation + teardown ordering only
    with _production_stack("INFO", tmp_path, monkeypatch) as stack:
        yield stack


class TestFullStackSeams:
    """Pins the full stack over the real renderers: one console render and one file line per record."""

    def test_first_party_warning_renders_once_on_console_once_in_file(
        self, full_stack: tuple[logging.Logger, TtyStringIO, Path]
    ) -> None:
        logger, stream, log_file = full_stack

        logger.warning("watch out")

        console = _console_text(stream)
        assert console.count("watch out") == 1
        assert "⚠ watch out" in console  # the hub renderer's badge line
        file_text = _file_text(log_file)
        assert file_text.count("watch out") == 1  # the FileLogRenderer's grammar line
        assert "WARNING [Pearlarr] watch out" in file_text

    def test_first_party_info_reaches_the_file_and_the_console_once_each(
        self, full_stack: tuple[logging.Logger, TtyStringIO, Path]
    ) -> None:
        """An unmigrated INFO one-liner renders once per renderer, both via the hub.

        The raw handler stands down (no double render). The hub renderer places
        the line and the `FileLogRenderer` keeps it.
        """

        logger, stream, log_file = full_stack

        logger.info("checking Frieren")

        assert _console_text(stream).count("checking Frieren") == 1
        assert _file_text(log_file).count("checking Frieren") == 1

    def test_first_party_debug_at_debug_config_renders_once_on_console_once_in_file(
        self,
        app_logger: logging.Logger,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """DEBUG chatter at DEBUG config on the live console - the route this migration built.

        The raw handler stands down, the bridge adopts visible, the renderer
        places the line, and the file keeps its grammar twin - once each.
        """

        del app_logger  # isolation + teardown ordering only
        with _production_stack("DEBUG", tmp_path, monkeypatch) as (logger, stream, log_file):
            logger.debug("cache hit")

            assert _console_text(stream).count("cache hit") == 1
            file_text = _file_text(log_file)
            assert file_text.count("cache hit") == 1
            assert "DEBUG [Pearlarr] cache hit" in file_text

    def test_third_party_warning_renders_once_on_console_once_in_file(
        self, full_stack: tuple[logging.Logger, TtyStringIO, Path]
    ) -> None:
        logger, stream, log_file = full_stack
        del logger
        library = _third_party("bridge-test-pool")

        library.warning("flaky pool")

        console = _console_text(stream)
        assert console.count("flaky pool") == 1
        assert "⚠ bridge-test-pool: flaky pool" in console
        # The FileLogRenderer is the file path, and the hub counts third-party
        # stragglers (N1, the deliberate tally fix).
        assert _file_text(log_file).count("flaky pool") == 1
        assert current_hub().counts.mark().warning == 1

    def test_third_party_info_reaches_the_file_only(self, full_stack: tuple[logging.Logger, TtyStringIO, Path]) -> None:
        logger, stream, log_file = full_stack
        del logger
        library = _third_party("bridge-test-chatty")

        library.info("handshake ok")

        assert "handshake ok" not in _console_text(stream)  # file_only at INFO+
        assert _file_text(log_file).count("handshake ok") == 1

    def test_warning_between_boot_steps_renders_at_the_boot_step_indent(
        self, full_stack: tuple[logging.Logger, TtyStringIO, Path]
    ) -> None:
        """THE motivating scenario: a chmod-style warning fires after a boot step closes.

        It lands under the boot step lines, not at column 0.
        """

        logger, stream, _log_file = full_stack
        boot = BootFlow()
        boot.banner()
        with boot.step("Reading config"):
            pass

        logger.warning("config is readable by other users")
        boot.end_boot()
        logger.warning("after the cockpit")

        lines = _console_text(stream).splitlines()
        (mid_boot,) = [line for line in lines if "readable by other users" in line]
        (after,) = [line for line in lines if "after the cockpit" in line]
        assert mid_boot.startswith("  ⚠ ")
        assert after.startswith("⚠ ")

    def test_two_scheduled_runs_keep_one_bridge_and_the_fresh_console(
        self,
        app_logger: logging.Logger,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two `setup_logger` + `begin_run` rounds simulate scheduled mode.

        The bridge stays singly-installed and the renderer resolves the
        CURRENT run's console.
        """

        del app_logger
        stream_one = TtyStringIO()
        monkeypatch.setattr(sys, "stdout", stream_one)
        # Windows CI has no VT console, the fake TTY plays a modern terminal.
        monkeypatch.setattr("rich.console.detect_legacy_windows", lambda: False)
        hub = OutputHub([], console=RichRenderer())
        install_hub(hub)
        bridge = install_bridge()
        try:
            logger = setup_logger(log_level="INFO", console_format="rich")
            hub.begin_run(console_format="rich", level=logging.INFO)

            stream_two = TtyStringIO()
            monkeypatch.setattr(sys, "stdout", stream_two)
            logger = setup_logger(log_level="INFO", console_format="rich")
            hub.begin_run(console_format="rich", level=logging.INFO)

            logger.warning("second cycle")

            assert [h for h in logger.handlers if isinstance(h, HubBridgeHandler)] == [bridge]
            assert "second cycle" not in _console_text(stream_one)
            assert "⚠ second cycle" in _console_text(stream_two)
        finally:
            uninstall_bridge()
            uninstall_hub()
