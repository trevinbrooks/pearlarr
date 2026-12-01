# pyright: strict
"""Tests for `pearlarr replay`, which prints a captured JSON stream back as text lines.

Each test runs the real command over a capture and checks its exit code, what it prints and what it says on
stderr. How one JSON line becomes its text line is in `tests/test_output_line_renderers.py`.
"""

import errno
import io
import json
import logging
import os
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import override

import pytest
from typer.testing import CliRunner

from pearlarr.arr_run_state import ArrRunStats
from pearlarr.cli import pearlarr_cli
from pearlarr.cli import replay as replay_command
from pearlarr.config import Arr
from pearlarr.output import (
    ArrRunSummaryReady,
    ArrRunTally,
    CapturedTrace,
    Diagnostic,
    Event,
    ItemStarted,
    JsonRenderer,
    NeedsActionCause,
    NeedsActionRow,
    PearlarrStarted,
    ScanStarted,
    ScopeId,
    ScopeKind,
    ScopeOpened,
    Severity,
    TitleHeader,
)
from pearlarr.output.events import TitleState

from .scan_goldens import SUMMARY_MINIMAL

# The text line replay prints for `_line()`. The time is the capture's own clock, whatever the reader's is.
_STARTED = "2026-01-01 18:00:00 INFO [run] Pearlarr started version=v1.4.2 data_dir=/config"
_WHAT_A_CAPTURE_IS = "expected a capture of a run's advanced.log_format: json output, or a subcommand's --json output"


def _line(**changed: object) -> str:
    """A run's first line as the JSON stream writes it, with the keys in `changed` set."""

    line: dict[str, object] = {
        "schema_version": 1,
        "time": "2026-01-01T18:00:00+09:00",
        "event": "pearlarr_started",
        "level": "INFO",
        "message": "Pearlarr started",
        "component": "run",
        "version": "v1.4.2",
        "data_dir": "/config",
    }
    return json.dumps(line | changed, ensure_ascii=False)


def _capture(folder: Path, *lines: str) -> Path:
    """A capture file in `folder` holding `lines`."""

    path = folder / "capture.jsonl"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _replay(source: Path | str, *, stdin: str | bytes | None = None) -> tuple[int, str, str]:
    """Run `pearlarr replay SOURCE`: its exit code, what it printed and what it said on stderr."""

    result = CliRunner().invoke(pearlarr_cli, ["replay", str(source)], input=stdin)
    return result.exit_code, result.stdout, result.stderr


_EPOCH = 1_751_990_000.0
# The stream stamps a line with local time and its offset, so `_EPOCH` prints back as local time.
_TS = datetime.fromtimestamp(_EPOCH).strftime("%Y-%m-%d %H:%M:%S")
_TITLE = ScopeId(ScopeKind.TITLE, 3)


def _capture_of_a_run(folder: Path, *events: Event) -> Path:
    """A capture file in `folder` holding what a run with `advanced.log_format: json` writes for `events`."""

    stream = io.StringIO()
    renderer = JsonRenderer(stream)
    renderer.set_level(logging.INFO)
    for event in events:
        renderer.handle(event, _EPOCH)
    path = folder / "capture.jsonl"
    path.write_text(stream.getvalue(), encoding="utf-8")
    return path


class _ClosedPipe(io.StringIO):
    """A stdout whose reader has gone, as `head` goes once it has its lines."""

    @override
    def write(self, s: str, /) -> int:
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")


class TestACaptureOfARun:
    """Each JSON line prints as one text line, and an error's traceback prints under its line."""

    def test_a_runs_json_stream_prints_line_by_line(self, tmp_path: Path) -> None:
        try:
            raise RuntimeError("Sonarr closed the connection")
        except RuntimeError as error:
            trace = CapturedTrace.from_exception(error)
        capture = _capture_of_a_run(
            tmp_path,
            PearlarrStarted(version="v1.4.2", data_dir="/config"),
            ScanStarted(arr=Arr.SONARR, total=182),
            ItemStarted(arr=Arr.SONARR, index=3, total=182, title="Frieren"),
            ScopeOpened(scope=_TITLE, label="Frieren: Beyond Journey's End"),
            TitleHeader(state=TitleState.CHECKING, title="Frieren: Beyond Journey's End", scope=_TITLE),
            Diagnostic(
                severity=Severity.ERROR,
                message="Frieren: unexpected error (Sonarr closed the connection) - moving on to the next library item",
                origin="Pearlarr",
                trace=trace,
            ),
        )

        printed = (
            f"{_TS} INFO [run] Pearlarr started version=v1.4.2 data_dir=/config\n"
            f"{_TS} INFO [scan] starting arr=sonarr total=182\n"
            f"{_TS} INFO [scan] item arr=sonarr index=3 total=182 name=Frieren\n"
            # The stream has a line for a title opening, which the text log doesn't write.
            f'{_TS} INFO [scope] scope opened kind=title serial=3 label="Frieren: Beyond Journey\'s End"\n'
            f'{_TS} INFO [sonarr › [3/182] Frieren › title] checking title="Frieren: Beyond Journey\'s End"\n'
            f"{_TS} ERROR [Pearlarr] Frieren: unexpected error (Sonarr closed the connection) - moving on to the "
            f'next library item during="Frieren: Beyond Journey\'s End"\n'
            f"{trace.plain}"
        )
        assert _replay(capture) == (0, printed, "")

    def test_a_summarys_records_print_as_json_on_its_line(self, tmp_path: Path) -> None:
        # The console writes a line for each record. Replay doesn't know one event from another, so the records
        # stay on the summary's line as the JSON the stream holds.
        stats = ArrRunStats(checked=182, up_to_date=181)
        stats.needs_action.append(
            NeedsActionRow(
                title="Monogatari",
                coverage=None,
                group="Okay-Subs",
                url="https://releases.moe/98765",
                reason="private tracker",
                cause=NeedsActionCause.PRIVATE_ONLY,
            ),
        )
        summary = ArrRunSummaryReady(replace(SUMMARY_MINIMAL.summary, tally=ArrRunTally.from_stats(stats)))

        printed = (
            f"{_TS} INFO [summary] arr run complete arr=sonarr checked=182 needs_action=1 grabbed=0 up_to_date=181 "
            "unchanged=0 warnings=0 errors=0 "
            r'needs_action_records="[{\"title\": \"Monogatari\", \"group\": \"Okay-Subs\", \"reason\": '
            r'\"private tracker\", \"cause\": \"private_only\", \"link\": \"https://releases.moe/98765\"}]" '
            "grabbed_records=[]\n"
        )
        assert _replay(_capture_of_a_run(tmp_path, summary)) == (0, printed, "")

    def test_a_dash_reads_the_capture_from_stdin(self) -> None:
        # docker logs pearlarr | pearlarr replay -
        # The stream is UTF-8 whatever the reader's system uses, so the folder's name comes through whole.
        line = _line(data_dir="/home/zoë/pearlarr")

        assert _replay("-", stdin=f"{line}\n") == (
            0,
            "2026-01-01 18:00:00 INFO [run] Pearlarr started version=v1.4.2 data_dir=/home/zoë/pearlarr\n",
            "",
        )

    def test_a_reader_that_stops_early_ends_replay_quietly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # pearlarr replay capture.jsonl | head
        # The command is called directly here, because the CLI runner puts its own stdout in place.
        capture = _capture(tmp_path, _line())
        monkeypatch.setattr(sys, "stdout", _ClosedPipe())

        succeeded = replay_command(str(capture))

        assert (succeeded, capsys.readouterr().err) == (True, "")


class TestAMessyCapture:
    """`docker logs` mixes a container's stderr into the stream, and none of it stops the read."""

    def test_lines_that_arent_events_are_skipped_and_counted(self, tmp_path: Path) -> None:
        capture = _capture(
            tmp_path,
            "Traceback (most recent call last):",
            "",
            _line(),
            "[]",
            '{"level": "info", "msg": "a line of another program\'s JSON log"}',
        )

        # The blank line isn't counted.
        assert _replay(capture) == (0, f"{_STARTED}\n", "Skipped 3 non-event lines\n")

    def test_a_byte_that_isnt_utf_8_doesnt_stop_the_read_of_a_file_or_of_stdin(self, tmp_path: Path) -> None:
        # One bad byte in a line of stderr noise, which is skipped, and one inside an event's message.
        damaged = _line(message="Pearlarr sta?ted").encode().replace(b"?", b"\xff")
        capture = b"\xff\xfe stderr noise\n" + _line().encode() + b"\n" + damaged + b"\n"
        in_a_file = tmp_path / "capture.jsonl"
        in_a_file.write_bytes(capture)

        replayed = (
            0,
            f"{_STARTED}\n2026-01-01 18:00:00 INFO [run] Pearlarr sta\ufffdted version=v1.4.2 data_dir=/config\n",
            "Skipped 1 non-event line\n",
        )
        assert (_replay(in_a_file), _replay("-", stdin=capture)) == (replayed, replayed)

    def test_a_unicode_line_separator_in_a_message_doesnt_split_its_line(self, tmp_path: Path) -> None:
        # U+2028 ends a line for `str.splitlines`, but not in a file.
        capture = _capture(tmp_path, _line(message="Pearlarr\u2028started"))

        assert _replay(capture) == (
            0,
            "2026-01-01 18:00:00 INFO [run] Pearlarr\u2028started version=v1.4.2 data_dir=/config\n",
            "",
        )

    def test_terminal_escapes_in_a_capture_print_as_text(self, tmp_path: Path) -> None:
        # A capture can come from anywhere. One that moves the cursor up to forge a line, or retitles the window,
        # must not reach the reader's terminal raw.
        capture = _capture(tmp_path, _line(message="\x1b[1A\x1b[2Kforged line", data_dir="\x1b]0;owned\x07"))

        printed = r"2026-01-01 18:00:00 INFO [run] \x1b[1A\x1b[2Kforged line version=v1.4.2 data_dir=\x1b]0;owned\x07"
        assert _replay(capture) == (0, f"{printed}\n", "")


class TestACaptureFromANewerPearlarr:
    """Replay knows the keys every line carries and nothing about each event, so a newer release's lines print."""

    def test_an_event_this_release_doesnt_have_prints_with_what_it_carries(self, tmp_path: Path) -> None:
        newer = (
            '{"schema_version": 1, "time": "2026-01-01T18:00:00+09:00", "event": "queue_trimmed", "level": "INFO", '
            '"message": "queue trimmed", "component": "queue", "removed": 3}'
        )

        assert _replay(_capture(tmp_path, newer)) == (
            0,
            "2026-01-01 18:00:00 INFO [queue] queue trimmed removed=3\n",
            "",
        )

    def test_another_schema_version_is_said_once_and_its_lines_still_print(self, tmp_path: Path) -> None:
        capture = _capture(tmp_path, _line(schema_version=2), _line(schema_version=2))

        assert _replay(capture) == (
            0,
            f"{_STARTED}\n{_STARTED}\n",
            "Stream states schema_version 2; this Pearlarr reads 1 - rendering best-effort\n",
        )


class TestNothingToPrint:
    """With nothing to print, replay exits 1 and says why."""

    def test_a_text_log_isnt_a_capture(self, tmp_path: Path) -> None:
        # Pearlarr.log holds text lines already.
        text_log = _capture(tmp_path, _STARTED, _STARTED)

        assert _replay(text_log) == (
            1,
            "",
            f"Skipped 2 non-event lines\nNo events found in {text_log} - {_WHAT_A_CAPTURE_IS}\n",
        )

    def test_an_empty_stdin_is_named_as_stdin(self) -> None:
        assert _replay("-", stdin="") == (1, "", f"No events found in stdin - {_WHAT_A_CAPTURE_IS}\n")

    def test_a_file_that_isnt_there_is_reported_with_the_systems_reason(self, tmp_path: Path) -> None:
        missing = tmp_path / "capture.jsonl"

        assert _replay(missing) == (
            1,
            "",
            f"Cannot read {missing} ([Errno 2] {os.strerror(errno.ENOENT)}: {str(missing)!r})\n",
        )


class TestALineNoReleaseWrote:
    """Every line a release has written carries `component`. Replay places a line that lacks it all the same."""

    def test_a_line_with_no_component_is_placed_by_its_origin_or_else_its_event(self, tmp_path: Path) -> None:
        with_an_origin = (
            '{"schema_version": 1, "time": "2026-01-01T18:00:00+09:00", "event": "diagnostic", "level": "ERROR", '
            '"message": "Could not open the cache", "origin": "Pearlarr"}'
        )
        with_neither = (
            '{"schema_version": 1, "time": "2026-01-01T18:00:00+09:00", "event": "cache_removed", "level": "INFO", '
            '"message": "cache removed", "cache_path": "/config/cache.db"}'
        )

        printed = (
            "2026-01-01 18:00:00 ERROR [Pearlarr] Could not open the cache\n"
            "2026-01-01 18:00:00 INFO [cache_removed] cache removed cache_path=/config/cache.db\n"
        )
        assert _replay(_capture(tmp_path, with_an_origin, with_neither)) == (0, printed, "")
