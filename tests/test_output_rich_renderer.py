# pyright: strict
"""Tests for the notes the console of a rich run writes, and its next run line.

A note is a line outside the scan's listing: a warning or an error of ours, or a line a library logged. Each test
hands the console a note after the events a run sends before it, at the level the run set, and compares the lines
written for it. The scan's own lines are in `tests/test_output_scan_render.py`, the boot's in
`tests/test_output_boot_region.py` and a wait pass's in `tests/test_output_wait_region.py`.
"""

import logging
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from rich.console import Console

from pearlarr.config import Arr
from pearlarr.log import LOG_NAME
from pearlarr.output import (
    ArrRunFinished,
    CapturedTrace,
    Diagnostic,
    Event,
    NextRunScheduled,
    RichRenderer,
    ScanFinished,
    ScopeClosed,
    ScopeId,
    ScopeKind,
    ScopeOpened,
    Severity,
    WaitKind,
    WaitStarted,
    diagnostic_text,
)

from .fakes import AsciiStringIO, feed_renderer, plain_lines, rich_renderer
from .scan_goldens import ITEM_STARTED_SONARR, SCAN_STARTED_SONARR

_BOOT = ScopeId(ScopeKind.BOOT, 1)
_WAIT = ScopeId(ScopeKind.WAIT, 3)

_BOOT_OPENS = ScopeOpened(scope=_BOOT, label="boot")
_TITLE_OPENS = ScopeOpened(scope=ScopeId(ScopeKind.TITLE, 2), label="Frieren: Beyond Journey's End")
_SCAN_DONE = ScanFinished(arr=Arr.SONARR)
_WAIT_PASS_OPENS = (
    ScopeOpened(scope=_WAIT, label="wait"),
    WaitStarted(total=3, progress_line_s=300.0, kind=WaitKind.BLOCKING, scope=_WAIT),
)
_ARR_RUN_ENDS = ArrRunFinished(arr=Arr.SONARR)


def _ours(severity: Severity, message: str) -> Diagnostic:
    return Diagnostic(severity=severity, message=message, origin=LOG_NAME)


_NOT_CONFIGURED = _ours(Severity.INFO, "Radarr not configured - not run")
_NO_SCENE_NUMBERS = _ours(Severity.DEBUG, "TheXEM has no scene numbers for TVDB 424536")
_KEY_REJECTED = _ours(Severity.ERROR, "Sonarr rejected the API key - check sonarr.api_key in your config")
_FOR_THE_FILE = replace(_ours(Severity.INFO, "Config schema v3 -> v4: no functional changes"), file_only=True)

# Lines a library logs. The logging bridge hands the console a library's info and debug lines only at DEBUG.
_REQUEST = Diagnostic(
    severity=Severity.INFO,
    message='HTTP Request: GET http://sonarr:8989/api/v3/series "HTTP/1.1 200 OK"',
    origin="httpx",
)
_POOL_FULL = Diagnostic(
    severity=Severity.WARNING,
    message="Connection pool is full, discarding connection: sonarr. Connection pool size: 10",
    origin="urllib3.connectionpool",
)
_POOL_FULL_LINE = (
    "⚠ urllib3.connectionpool: Connection pool is full, discarding connection: sonarr. Connection pool size: 10"
)


def _written(*notes: Event, after: Sequence[Event] = (), level: int = logging.INFO) -> list[str]:
    """The lines the console writes for `notes` at `level`, handed over after the events a run sends before them."""

    renderer, stream = rich_renderer(width=120)
    renderer.set_level(level)
    feed_renderer(renderer, *after)
    stream.seek(0)
    stream.truncate()
    feed_renderer(renderer, *notes)
    return plain_lines(stream)


class TestWhereANoteLands:
    """A note is indented while the run is in a boot, under an item or in a wait pass, and at the margin otherwise."""

    @pytest.mark.parametrize(
        ("after", "line"),
        [
            pytest.param((_BOOT_OPENS,), f"  {_POOL_FULL_LINE}", id="in-the-boot"),
            pytest.param(
                (_BOOT_OPENS, ScopeClosed(scope=_BOOT), SCAN_STARTED_SONARR),
                _POOL_FULL_LINE,
                id="before-the-first-item",
            ),
            pytest.param(
                (SCAN_STARTED_SONARR, ITEM_STARTED_SONARR), f"  {_POOL_FULL_LINE}", id="between-an-items-titles"
            ),
            pytest.param(
                (SCAN_STARTED_SONARR, ITEM_STARTED_SONARR, _TITLE_OPENS), f"  {_POOL_FULL_LINE}", id="in-a-title"
            ),
            pytest.param(
                (SCAN_STARTED_SONARR, ITEM_STARTED_SONARR, _TITLE_OPENS, _SCAN_DONE),
                _POOL_FULL_LINE,
                id="after-the-scan",
            ),
            pytest.param(
                (SCAN_STARTED_SONARR, _SCAN_DONE, *_WAIT_PASS_OPENS), f"  {_POOL_FULL_LINE}", id="in-a-wait-pass"
            ),
            # An arr run that fails says it ended before its error is reported, so the error isn't indented under
            # the title or the boot it stopped in.
            pytest.param(
                (SCAN_STARTED_SONARR, ITEM_STARTED_SONARR, _TITLE_OPENS, _ARR_RUN_ENDS),
                _POOL_FULL_LINE,
                id="after-an-arr-run-that-stopped-in-a-title",
            ),
            pytest.param((_BOOT_OPENS, _ARR_RUN_ENDS), _POOL_FULL_LINE, id="after-an-arr-run-that-stopped-in-its-boot"),
        ],
    )
    def test_a_note_lands_where_the_run_is(self, after: tuple[Event, ...], line: str) -> None:
        assert _written(_POOL_FULL, after=after) == [line]


class TestWhichNotesALevelKeeps:
    """The console keeps our notes from info up and a library's warnings, until the level is DEBUG or CRITICAL."""

    @pytest.mark.parametrize(
        ("level", "note", "lines"),
        [
            pytest.param(logging.INFO, _NOT_CONFIGURED, ["Radarr not configured - not run"], id="our-info-note"),
            pytest.param(
                logging.ERROR, _NOT_CONFIGURED, ["Radarr not configured - not run"], id="our-info-note-at-error"
            ),
            pytest.param(logging.INFO, _NO_SCENE_NUMBERS, [], id="our-debug-note"),
            pytest.param(
                logging.DEBUG,
                _NO_SCENE_NUMBERS,
                ["TheXEM has no scene numbers for TVDB 424536"],
                id="our-debug-note-at-debug",
            ),
            pytest.param(logging.CRITICAL, _KEY_REJECTED, [], id="our-error-at-critical"),
            pytest.param(
                logging.DEBUG,
                _REQUEST,
                ['httpx: HTTP Request: GET http://sonarr:8989/api/v3/series "HTTP/1.1 200 OK"'],
                id="a-librarys-info-line-at-debug",
            ),
            pytest.param(logging.ERROR, _POOL_FULL, [_POOL_FULL_LINE], id="a-librarys-warning-at-error"),
            pytest.param(logging.CRITICAL, _POOL_FULL, [], id="a-librarys-warning-at-critical"),
            pytest.param(logging.INFO, _FOR_THE_FILE, [], id="a-note-for-the-file"),
        ],
    )
    def test_a_note_is_written_or_held_back_by_the_runs_level(
        self, level: int, note: Diagnostic, lines: list[str]
    ) -> None:
        assert _written(note, level=level) == lines


class TestANotesLine:
    """A warning, an error and a critical line lead with a badge. An info or debug note is dim, with none."""

    _BADGED = (
        _ours(Severity.WARNING, "radarr.url is set but radarr.api_key is not - Radarr is not run"),
        _KEY_REJECTED,
        _ours(Severity.CRITICAL, "Invalid log level 'VERBOSE' - defaulting to 'INFO'"),
    )

    def test_each_severity_has_its_badge(self) -> None:
        assert _written(*self._BADGED) == [
            "⚠ radarr.url is set but radarr.api_key is not - Radarr is not run",
            "✖ Sonarr rejected the API key - check sonarr.api_key in your config",
            "‼ Invalid log level 'VERBOSE' - defaulting to 'INFO'",
        ]

    def test_a_console_that_cant_show_the_glyphs_gets_the_badges_as_words(self) -> None:
        stream = AsciiStringIO()
        # `legacy_windows` is off so the stream's encoding alone decides.
        console = Console(file=stream, force_terminal=True, legacy_windows=False, width=100)

        feed_renderer(RichRenderer(lambda: console), *self._BADGED)

        assert plain_lines(stream) == [
            "WARNING  radarr.url is set but radarr.api_key is not - Radarr is not run",
            "ERROR    Sonarr rejected the API key - check sonarr.api_key in your config",
            "CRITICAL Invalid log level 'VERBOSE' - defaulting to 'INFO'",
        ]

    def test_an_info_note_is_dim(self) -> None:
        text = diagnostic_text(_NOT_CONFIGURED, indented=False, use_unicode=True)

        assert (text.plain, str(text.style)) == ("Radarr not configured - not run", "grey50")

    def test_brackets_in_a_note_are_text_not_markup(self) -> None:
        # Rich reads a bracket that opens with a lowercase letter as a style tag, so a release group's tag is what
        # markup would swallow.
        note = _ours(
            Severity.WARNING,
            "Could not parse [sam] Frieren - 01.mkv via Sonarr (malformed response: episodes: list_type)",
        )

        assert _written(note) == [
            "⚠ Could not parse [sam] Frieren - 01.mkv via Sonarr (malformed response: episodes: list_type)"
        ]

    def test_an_error_with_a_traceback_prints_it_under_its_line(self) -> None:
        try:
            raise PermissionError(13, "Permission denied", "/data/config.yml")
        except PermissionError as error:
            trace = CapturedTrace.from_exception(error)
        note = replace(_ours(Severity.ERROR, "Could not load config /data/config.yml - skipping this run"), trace=trace)

        lines = _written(note)

        assert (lines[0], lines[-1]) == (
            "✖ Could not load config /data/config.yml - skipping this run",
            "PermissionError: [Errno 13] Permission denied: '/data/config.yml'",
        )
        assert "Traceback (most recent call last)" in lines[1]


class TestTheNextRunLine:
    """A scheduled run ends by saying when the next one starts."""

    # A Thursday.
    _AT = datetime(2026, 1, 1, 23, 5, tzinfo=timezone(timedelta(hours=-5)))

    def test_it_names_the_weekday_and_the_time(self) -> None:
        assert _written(NextRunScheduled(at=self._AT)) == ["Next scheduled run at Thu 23:05"]

    def test_a_level_above_info_hides_it(self) -> None:
        assert _written(NextRunScheduled(at=self._AT), level=logging.WARNING) == []
