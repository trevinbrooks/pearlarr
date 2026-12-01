# pyright: strict, reportPrivateUsage=false
# reportPrivateUsage is off for the skip-set pins alone: _TEXT_SKIP/_JSON_SKIP are
# deliberately private tables, imported to pin their exact membership.
"""Tests for the lines and JSON objects the renderers write for each output event, and the log file they go to.

A text line reads `time LEVEL [where] message key=value ...`. The console without a live display and the log file
write the same lines. The JSON stream writes one object per event with the same facts.
"""

import errno
import io
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final, get_args, override

import pytest

from pearlarr.arr_run_state import ArrRunStats
from pearlarr.boundary import Json
from pearlarr.config import Arr
from pearlarr.json_narrow import is_json_list, is_json_obj
from pearlarr.output import (
    ArrRunFinished,
    ArrRunSummary,
    ArrRunSummaryReady,
    ArrRunTally,
    BootReady,
    BootStepFinished,
    BootStepProgressed,
    BootStepSlow,
    BootStepStarted,
    CacheBackedUp,
    CacheIntegrityReported,
    CacheRemoved,
    CacheRestored,
    CacheStatsReported,
    CapReached,
    ConfigMigrated,
    ConfigUpToDate,
    ConfigValidated,
    Diagnostic,
    EffectiveConfigShown,
    Event,
    FileLogRenderer,
    GrabAction,
    GrabbedRow,
    GrabFailed,
    GrabStatus,
    GroupLabel,
    ItemStarted,
    JsonRenderer,
    NeedsActionCause,
    NeedsActionRow,
    NextRunScheduled,
    PathsShown,
    PearlarrStarted,
    Phase,
    PlacedBy,
    PlainRenderer,
    ReleaseLabel,
    ReleaseSkipped,
    RowFinished,
    ScanFinished,
    ScanStarted,
    ScheduledRunStarted,
    ScopeClosed,
    ScopeId,
    ScopeKind,
    ScopeOpened,
    Severity,
    StarterConfigWritten,
    StyledValue,
    TitleDetail,
    TitleHeader,
    TitleRow,
    TorrentView,
    WaitFinished,
    WaitKind,
    WaitProgress,
    WaitSnapshot,
    WaitStarted,
    line_renderers,
)
from pearlarr.output.events import TitleState
from pearlarr.output.line_renderers import _JSON_SKIP, _TEXT_SKIP
from pearlarr.output.trace import CapturedTrace
from pearlarr.releases import AnotherTitlesCounts, SkipReason
from pearlarr.wait_types import Outcome, OutcomeKind

from .builders import files_left_for_hand_import, order_only_hand_import_files
from .scan_goldens import SUMMARY_MINIMAL

_EPOCH = 1_751_990_000.0
# _EPOCH as a text line writes it, and as the JSON stream writes it: local time, the JSON one with its UTC offset.
_TS = datetime.fromtimestamp(_EPOCH).strftime("%Y-%m-%d %H:%M:%S")
_TIME = datetime.fromtimestamp(_EPOCH).astimezone().isoformat(timespec="seconds")

_BOOT = ScopeId(ScopeKind.BOOT, 1)
_STEP = ScopeId(ScopeKind.BOOT_STEP, 1)
_TITLE = ScopeId(ScopeKind.TITLE, 3)
_DEFERRED_WAIT = ScopeId(ScopeKind.WAIT, 4)
_WAIT = ScopeId(ScopeKind.WAIT, 3)

_IN_A_BOOT_STEP: Final[tuple[Event, ...]] = (
    ScopeOpened(scope=_BOOT, label="boot"),
    BootStepStarted(scope=_STEP, label="Fetching SeaDex entries"),
)
_IN_A_TITLE: Final[tuple[Event, ...]] = (
    ScanStarted(arr=Arr.SONARR, total=182),
    ItemStarted(arr=Arr.SONARR, index=3, total=182, title="Frieren"),
    ScopeOpened(scope=_TITLE, label="Frieren: Beyond Journey's End"),
)
# A wait pass opens under its arr once the arr's scan is done.
_SONARR_SCAN_DONE: Final[tuple[Event, ...]] = (ScanStarted(arr=Arr.SONARR, total=182), ScanFinished(arr=Arr.SONARR))


def _wait_pass_opens(kind: WaitKind) -> tuple[Event, ...]:
    return (
        ScopeOpened(scope=_WAIT, label="wait"),
        WaitStarted(total=3, progress_line_s=300.0, kind=kind, scope=_WAIT),
    )


_IN_A_WAIT_PASS: Final = (*_SONARR_SCAN_DONE, *_wait_pass_opens(WaitKind.BLOCKING))


def _written(*events: Event, after: Sequence[Event] = (), level: int = logging.INFO) -> str:
    """What the console writes for `events`, sent after the events in `after`, at `level`."""

    console = io.StringIO()
    renderer = PlainRenderer(console)
    renderer.set_level(level)
    for event in after:
        renderer.handle(event, _EPOCH)
    start = console.tell()
    for event in events:
        renderer.handle(event, _EPOCH)
    return console.getvalue()[start:]


def _trace_of(error: Exception) -> CapturedTrace:
    """The traceback of `error` as it is captured when it is raised."""

    try:
        raise error
    except Exception as raised:
        return CapturedTrace.from_exception(raised)


def _summary_with_records() -> ArrRunSummaryReady:
    """A Sonarr run's summary with one title grabbed and one that needs action."""

    stats = ArrRunStats(checked=182, up_to_date=161, unchanged=14)
    stats.downloading = 1
    stats.grabbed.append(
        GrabbedRow(
            title="Frieren: Beyond Journey's End",
            coverage="S01 E01-E28",
            url="https://releases.moe/154587",
            name="[SubsPlease] Sousou no Frieren",
            group="SubsPlease",
        ),
    )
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
    return ArrRunSummaryReady(
        ArrRunSummary(
            arr=Arr.SONARR,
            dry_run_note=None,
            grabbed_count=1,
            tally=ArrRunTally.from_stats(stats),
            wait_mode_on=True,
            warnings=2,
            errors=0,
            elapsed_s=401.0,
            tip=NeedsActionCause.PRIVATE_ONLY,
        ),
    )


class TestTheLineEachEventWrites:
    """Each event a run sends writes one line, or a block of lines for the summary."""

    def test_each_line_carries_the_time_it_was_written(self) -> None:
        console = io.StringIO()
        renderer = PlainRenderer(console)

        renderer.handle(ScheduledRunStarted(number=2), _EPOCH)
        renderer.handle(PearlarrStarted(version="v1.4.2", data_dir="/config"), _EPOCH + 1)

        a_second_later = datetime.fromtimestamp(_EPOCH + 1).strftime("%Y-%m-%d %H:%M:%S")
        assert console.getvalue() == (
            f"{_TS} INFO [run] scheduled run started number=2\n"
            f"{a_second_later} INFO [run] Pearlarr started version=v1.4.2 data_dir=/config\n"
        )

    @pytest.mark.parametrize(
        ("event", "line"),
        [
            pytest.param(
                PearlarrStarted(version="v1.4.2", data_dir="/config"),
                f"{_TS} INFO [run] Pearlarr started version=v1.4.2 data_dir=/config\n",
                id="started",
            ),
            # Pearlarr has no version when it runs from a checkout that isn't installed.
            pytest.param(
                PearlarrStarted(version="", data_dir="/config"),
                f"{_TS} INFO [run] Pearlarr started data_dir=/config\n",
                id="started-without-a-version",
            ),
            pytest.param(
                NextRunScheduled(at=datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=timezone(timedelta(hours=-5)))),
                f"{_TS} INFO [run] next run scheduled at=2026-01-02T03:04:05-05:00\n",
                id="next-run",
            ),
            pytest.param(
                ScanStarted(arr=Arr.SONARR, total=182),
                f"{_TS} INFO [scan] starting arr=sonarr total=182\n",
                id="scan",
            ),
            pytest.param(
                ItemStarted(arr=Arr.SONARR, index=3, total=182, title="Frieren"),
                f"{_TS} INFO [scan] item arr=sonarr index=3 total=182 name=Frieren\n",
                id="item",
            ),
        ],
    )
    def test_a_run_event_writes_its_line(self, event: Event, line: str) -> None:
        assert _written(event) == line

    @pytest.mark.parametrize(
        ("event", "line"),
        [
            pytest.param(
                BootStepFinished(
                    scope=_STEP,
                    label="Fetching SeaDex entries",
                    outcome=OutcomeKind.IMPORTED,
                    detail="182 entries",
                    elapsed_s=1.84,
                ),
                f'{_TS} INFO [boot › Fetching SeaDex entries] done outcome=ok detail="182 entries" elapsed_s=1.84\n',
                id="done",
            ),
            # A step that warned stays INFO: the warning has its own line.
            pytest.param(
                BootStepFinished(
                    scope=_STEP,
                    label="Fetching SeaDex entries",
                    outcome=OutcomeKind.LEFT,
                    detail="unreachable",
                    elapsed_s=10.0,
                ),
                f"{_TS} INFO [boot › Fetching SeaDex entries] done outcome=warned detail=unreachable elapsed_s=10.00\n",
                id="warned",
            ),
            pytest.param(
                BootStepSlow(scope=_STEP, label="Fetching SeaDex entries"),
                f"{_TS} INFO [boot › Fetching SeaDex entries] in progress\n",
                id="slow",
            ),
        ],
    )
    def test_a_boot_step_writes_its_line_under_the_boot(self, event: Event, line: str) -> None:
        assert _written(event, after=_IN_A_BOOT_STEP) == line

    @pytest.mark.parametrize(
        ("event", "line"),
        [
            pytest.param(
                TitleHeader(
                    state=TitleState.CHECKING,
                    title="Frieren: Beyond Journey's End",
                    anilist_id=154587,
                    coverage="S01 E01-E28",
                    url="https://releases.moe/154587",
                    incomplete=True,
                    scope=_TITLE,
                ),
                f"{_TS} INFO [sonarr › [3/182] Frieren › title] checking "
                f'title="Frieren: Beyond Journey\'s End" anilist_id=154587 coverage="S01 E01-E28" '
                "link=https://releases.moe/154587 incomplete=true\n",
                id="header",
            ),
            pytest.param(
                GrabAction(
                    status=GrabStatus.GRABBING,
                    groups=(GroupLabel("SubsPlease"), GroupLabel("Kowo", ("Deband Recommended",))),
                    grabbed=(ReleaseLabel("[SubsPlease] Sousou no Frieren (01-28) (1080p)", "SubsPlease"),),
                    in_qbit=(ReleaseLabel("", "Kowo"),),
                    waiting_to_import=True,
                    scope=_TITLE,
                ),
                f"{_TS} INFO [sonarr › [3/182] Frieren › title] grabbing release waiting_to_import=true "
                'groups="SubsPlease; Kowo [Deband Recommended]" '
                'grabbed="[SubsPlease] Sousou no Frieren (01-28) (1080p)" in_qbittorrent=Kowo\n',
                id="grabbing",
            ),
            pytest.param(
                GrabAction(
                    status=GrabStatus.WOULD_GRAB,
                    groups=(GroupLabel("SubsPlease"),),
                    grabbed=(ReleaseLabel("[SubsPlease] Sousou no Frieren (01-28) (1080p)", "SubsPlease"),),
                    in_qbit=(),
                    scope=_TITLE,
                ),
                f"{_TS} INFO [sonarr › [3/182] Frieren › title] would grab release (dry run) "
                'groups=SubsPlease grabbed="[SubsPlease] Sousou no Frieren (01-28) (1080p)"\n',
                id="would-grab-on-a-dry-run",
            ),
            pytest.param(
                GrabAction(
                    status=GrabStatus.ALREADY_IN_QBIT,
                    groups=(GroupLabel("SubsPlease"),),
                    grabbed=(),
                    in_qbit=(ReleaseLabel("[SubsPlease] Sousou no Frieren (01-28) (1080p)", "SubsPlease"),),
                    scope=_TITLE,
                ),
                f"{_TS} INFO [sonarr › [3/182] Frieren › title] release already in qBittorrent "
                'groups=SubsPlease in_qbittorrent="[SubsPlease] Sousou no Frieren (01-28) (1080p)"\n',
                id="already-in-qbittorrent",
            ),
            pytest.param(
                ReleaseSkipped(
                    group="Kowo",
                    tracker="Nyaa",
                    reason=SkipReason.PLACED_ELSEWHERE,
                    url="https://nyaa.si/view/1693872",
                    counts=AnotherTitlesCounts(another_titles=12, unplaced=0),
                    scope=_TITLE,
                ),
                f"{_TS} WARNING [sonarr › [3/182] Frieren › title] release skipped group=Kowo tracker=Nyaa "
                "reason=placed_elsewhere another_titles=12 unplaced=0 link=https://nyaa.si/view/1693872\n",
                id="skipped",
            ),
        ],
    )
    def test_a_title_event_writes_its_line_under_the_title(self, event: Event, line: str) -> None:
        assert _written(event, after=_IN_A_TITLE) == line

    @pytest.mark.parametrize(
        ("kind", "line"),
        [
            pytest.param(
                WaitKind.BLOCKING, f"{_TS} INFO [sonarr › wait] waiting wait_pass=blocking total=3\n", id="blocking"
            ),
            pytest.param(
                WaitKind.DEFERRED, f"{_TS} INFO [sonarr › wait] looking wait_pass=deferred total=3\n", id="deferred"
            ),
        ],
    )
    def test_a_wait_pass_writes_its_start_line_under_the_arr(self, kind: WaitKind, line: str) -> None:
        assert _written(*_wait_pass_opens(kind), after=_SONARR_SCAN_DONE) == line

    @pytest.mark.parametrize(
        ("finished", "line"),
        [
            pytest.param(
                RowFinished(
                    label="[SubsPlease] Sousou no Frieren - 28 (1080p)",
                    outcome=Outcome.DOWNLOAD_TIMED_OUT,
                    files=None,
                    waited_s=600.0,
                    scope=_WAIT,
                ),
                f'{_TS} WARNING [sonarr › wait] timed out torrent="[SubsPlease] Sousou no Frieren - 28 (1080p)" '
                "waited_s=600.00\n",
                id="timed-out",
            ),
            pytest.param(
                RowFinished(
                    label="[Kowo] Dungeon Meshi (01-24)",
                    outcome=Outcome.NOTHING_PLACED,
                    files=None,
                    waited_s=15.0,
                    left_for_hand_import=files_left_for_hand_import(
                        "[Kowo] Dungeon Meshi - 01.mkv", "[Kowo] Dungeon Meshi - 02.mkv"
                    ),
                    scope=_WAIT,
                ),
                f'{_TS} WARNING [sonarr › wait] unplaced torrent="[Kowo] Dungeon Meshi (01-24)" '
                'hand_import_files="[Kowo] Dungeon Meshi - 01.mkv; [Kowo] Dungeon Meshi - 02.mkv" waited_s=15.00\n',
                id="files-left-for-a-hand-import",
            ),
            pytest.param(
                RowFinished(
                    label="[grp] Show Ending S1",
                    outcome=Outcome.PARTIAL,
                    files=None,
                    waited_s=15.0,
                    left_for_hand_import=order_only_hand_import_files(),
                    scope=_WAIT,
                ),
                f'{_TS} WARNING [sonarr › wait] partial torrent="[grp] Show Ending S1" '
                'detail="S04 E01 is still missing in Sonarr. This torrent is numbered by the DVD order, and 2 of its '
                "files are DVD episodes that aren't in Sonarr's list, so Pearlarr can't tell where they belong.\" "
                'hand_import_files="DVD S07E01: [grp] Show Ending S1 - 01 [ABCD1234].mkv; '
                'DVD S07E02: [grp] Show Ending S1 - 02 [ABCD1234].mkv" waited_s=15.00\n',
                id="files-left-with-the-order-explained",
            ),
        ],
    )
    def test_a_finished_torrent_writes_its_outcome_line(self, finished: RowFinished, line: str) -> None:
        assert _written(finished, after=_IN_A_WAIT_PASS) == line

    def test_an_error_writes_its_traceback_under_its_line(self) -> None:
        trace = _trace_of(RuntimeError("Sonarr closed the connection"))
        error = Diagnostic(
            severity=Severity.ERROR,
            message="Auto import failed for [Kowo] Dungeon Meshi (01-24) - leaving it for a later run",
            origin="Pearlarr",
            trace=trace,
        )

        assert _written(error, after=_IN_A_WAIT_PASS) == (
            f"{_TS} ERROR [Pearlarr] Auto import failed for [Kowo] Dungeon Meshi (01-24) - leaving it for a later run "
            f"during=wait\n{trace.plain}"
        )

    def test_a_summary_writes_a_head_line_then_a_line_per_record(self) -> None:
        assert _written(_summary_with_records()) == (
            f"{_TS} INFO [summary] arr run complete arr=sonarr checked=182 needs_action=1 grabbed=1 "
            "downloading=1 up_to_date=161 unchanged=14 warnings=2 errors=0 elapsed_s=401.00 tip=private_only\n"
            f"{_TS} WARNING [summary] needs action title=Monogatari group=Okay-Subs "
            'reason="private tracker" cause=private_only link=https://releases.moe/98765\n'
            f'{_TS} INFO [summary] grabbed title="Frieren: Beyond Journey\'s End" coverage="S01 E01-E28" '
            'group=SubsPlease torrent="[SubsPlease] Sousou no Frieren" link=https://releases.moe/154587\n'
        )

    def test_a_dry_run_summary_says_it_was_a_dry_run(self) -> None:
        dry_run = ArrRunSummaryReady(replace(SUMMARY_MINIMAL.summary, dry_run_note="nothing grabbed"))

        assert _written(dry_run) == (
            f'{_TS} INFO [summary] arr run complete arr=sonarr dry_run=true note="nothing grabbed" checked=0 '
            "needs_action=0 grabbed=0 up_to_date=0 unchanged=0 warnings=0 errors=0\n"
        )


class TestHowTextFromOutsideIsWritten:
    """Text from Sonarr, trackers and config files can't break a line or reach the terminal raw."""

    @pytest.mark.parametrize(
        ("error", "written"),
        [
            pytest.param("Forbidden", "Forbidden", id="a-word"),
            pytest.param("Connection refused", '"Connection refused"', id="a-space"),
            pytest.param('tracker said "denied"', r'"tracker said \"denied\""', id="a-quote"),
            pytest.param('{"error":"denied"}', r'"{\"error\":\"denied\"}"', id="a-quote-and-no-space"),
            pytest.param("status=403", '"status=403"', id="an-equals-sign"),
            pytest.param(
                "tracker said:\nunregistered torrent", r'"tracker said:\nunregistered torrent"', id="a-newline"
            ),
            # An escape sequence that would retitle the terminal window.
            pytest.param("\x1b]0;owned\x07", r"\x1b]0;owned\x07", id="a-terminal-escape"),
        ],
    )
    def test_a_value_is_quoted_and_escaped_so_it_reads_as_one_value(self, error: str, written: str) -> None:
        failed = GrabFailed(group="SubsPlease", url="https://nyaa.si/view/1693872", error=error, scope=_TITLE)

        assert _written(failed, after=_IN_A_TITLE) == (
            f"{_TS} WARNING [sonarr › [3/182] Frieren › title] grab failed group=SubsPlease "
            f"link=https://nyaa.si/view/1693872 error={written}\n"
        )

    def test_a_newline_in_a_message_is_escaped_so_the_line_stays_whole(self) -> None:
        invalid_config = Diagnostic(
            severity=Severity.ERROR,
            message="Invalid configuration in /config/config.yml:\n  - sonar: unknown key\n"
            "Fix the listed keys and re-run - skipping this run",
            origin="Pearlarr",
        )

        assert _written(invalid_config, after=(ScopeOpened(scope=_BOOT, label="boot"),)) == (
            rf"{_TS} ERROR [Pearlarr] Invalid configuration in /config/config.yml:\n  - sonar: unknown key\n"
            "Fix the listed keys and re-run - skipping this run during=boot\n"
        )

    def test_a_newline_in_a_title_from_sonarr_is_escaped_in_the_place(self) -> None:
        in_the_title = (
            ScanStarted(arr=Arr.SONARR, total=182),
            ItemStarted(arr=Arr.SONARR, index=3, total=182, title="Frieren\nBeyond Journey's End"),
            ScopeOpened(scope=_TITLE, label="Frieren: Beyond Journey's End"),
        )
        header = TitleHeader(state=TitleState.CHECKING, title="Frieren: Beyond Journey's End", scope=_TITLE)

        assert _written(header, after=in_the_title) == (
            rf"{_TS} INFO [sonarr › [3/182] Frieren\nBeyond Journey's End › title] checking "
            'title="Frieren: Beyond Journey\'s End"\n'
        )


class _ConsoleRefusingWrites(io.StringIO):
    """A console whose writes fail while `refusing` is set, as a full pipe refuses them for a moment."""

    def __init__(self) -> None:
        super().__init__()
        self.refusing = True

    @override
    def write(self, s: str, /) -> int:
        if self.refusing:
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        return super().write(s)


class TestWhereALineSaysItIs:
    """A line names its place, and a note from no particular place says where the run was."""

    @pytest.mark.parametrize(
        ("before", "note", "line"),
        [
            pytest.param(
                _IN_A_BOOT_STEP,
                Diagnostic(
                    severity=Severity.WARNING,
                    message="SeaDex request failed (HTTP 503) - affected titles are not checked this run",
                    origin="Pearlarr",
                ),
                f"{_TS} WARNING [Pearlarr] SeaDex request failed (HTTP 503) - affected titles are not checked this "
                'run during="Fetching SeaDex entries"\n',
                id="inside-a-boot-step",
            ),
            pytest.param(
                (),
                Diagnostic(
                    severity=Severity.CRITICAL,
                    message="Invalid log level 'VERBOSE' - defaulting to 'INFO'",
                    origin="Pearlarr",
                ),
                f"{_TS} CRITICAL [Pearlarr] Invalid log level 'VERBOSE' - defaulting to 'INFO'\n",
                id="before-anything-opens",
            ),
            # A fact posted on a title after it closed comes back as a note that names the title itself.
            pytest.param(
                (*_IN_A_TITLE, ScopeClosed(scope=_TITLE)),
                Diagnostic(
                    severity=Severity.WARNING,
                    message="grab failed: SubsPlease (Connection refused) "
                    "[after title 'Frieren: Beyond Journey's End' closed]",
                    origin="output.late.title",
                    placed_by=PlacedBy.HANDLE,
                ),
                f"{_TS} WARNING [output.late.title] grab failed: SubsPlease (Connection refused) "
                "[after title 'Frieren: Beyond Journey's End' closed]\n",
                id="from-a-closed-title",
            ),
        ],
    )
    def test_a_note_says_where_the_run_was_when_it_has_no_place_of_its_own(
        self, before: tuple[Event, ...], note: Diagnostic, line: str
    ) -> None:
        assert _written(note, after=before) == line

    def test_a_line_that_failed_to_write_still_moves_the_place(self) -> None:
        console = _ConsoleRefusingWrites()
        renderer = PlainRenderer(console)
        scan, item, title_opened = _IN_A_TITLE
        with pytest.raises(BlockingIOError):
            renderer.handle(scan, _EPOCH)
        with pytest.raises(BlockingIOError):
            renderer.handle(item, _EPOCH)
        console.refusing = False

        renderer.handle(title_opened, _EPOCH)
        renderer.handle(
            TitleHeader(state=TitleState.CHECKING, title="Frieren: Beyond Journey's End", scope=_TITLE), _EPOCH
        )

        assert console.getvalue() == (
            f'{_TS} INFO [sonarr › [3/182] Frieren › title] checking title="Frieren: Beyond Journey\'s End"\n'
        )


class TestWhichLinesALevelKeeps:
    """The console and the log file keep each line at or above the level, line by line."""

    def test_a_warning_level_keeps_only_the_summary_lines_that_need_action(self) -> None:
        assert _written(_summary_with_records(), level=logging.WARNING) == (
            f"{_TS} WARNING [summary] needs action title=Monogatari group=Okay-Subs "
            'reason="private tracker" cause=private_only link=https://releases.moe/98765\n'
        )

    def test_lines_the_level_hides_still_move_the_place(self) -> None:
        skipped = ReleaseSkipped(group="Okay-Subs", tracker="AnimeBytes", reason=SkipReason.PRIVATE_ONLY, scope=_TITLE)

        assert _written(skipped, after=_IN_A_TITLE, level=logging.WARNING) == (
            f"{_TS} WARNING [sonarr › [3/182] Frieren › title] release skipped group=Okay-Subs tracker=AnimeBytes "
            "reason=private_only\n"
        )


_THREE_TORRENTS: Final = (
    TorrentView(key="a1", label="[SubsPlease] Sousou no Frieren - 28 (1080p)"),
    TorrentView(key="b2", label="[Kowo] Dungeon Meshi (01-24)"),
    TorrentView(key="c3", label="[Okay-Subs] Monogatari Series (BD 1080p)"),
)


def _pass_start() -> WaitProgress:
    """The wait pass's first snapshot, taken before its first poll."""

    return WaitProgress(snapshot=WaitSnapshot(torrents=_THREE_TORRENTS), scope=_WAIT)


def _snapshot(elapsed_s: float) -> WaitProgress:
    """The wait pass `elapsed_s` in, with two torrents downloading and one importing."""

    frieren, dungeon_meshi, monogatari = _THREE_TORRENTS
    torrents = (
        replace(frieren, phase=Phase.DOWNLOADING),
        replace(dungeon_meshi, phase=Phase.DOWNLOADING),
        replace(monogatari, phase=Phase.IMPORTING),
    )
    return WaitProgress(snapshot=WaitSnapshot(torrents=torrents, elapsed_s=elapsed_s), scope=_WAIT)


class TestTheStillWaitingLine:
    """A wait pass says it is still waiting once per interval, so a long wait never looks hung."""

    def test_a_still_waiting_line_is_written_once_a_full_interval_has_passed(self) -> None:
        assert _written(_pass_start(), _snapshot(299.0), _snapshot(300.0), after=_IN_A_WAIT_PASS) == (
            f"{_TS} INFO [sonarr › wait] still waiting downloading=2 importing=1 not_polled=0 elapsed_s=300.00\n"
        )

    def test_a_second_wait_pass_writes_its_first_line_an_interval_after_it_starts(self) -> None:
        # The deferred pass polls once, and a slow import can hold that poll past the interval.
        carried_over = TorrentView(key="d4", label="[Kowo] Dungeon Meshi - 25 (1080p)")
        deferred_pass = (
            ScopeOpened(scope=_DEFERRED_WAIT, label="wait"),
            WaitStarted(total=1, progress_line_s=300.0, kind=WaitKind.DEFERRED, scope=_DEFERRED_WAIT),
            WaitProgress(snapshot=WaitSnapshot(torrents=(carried_over,)), scope=_DEFERRED_WAIT),
            WaitProgress(
                snapshot=WaitSnapshot(
                    torrents=(replace(carried_over, phase=Phase.FINISHED, outcome=Outcome.IMPORTED),), elapsed_s=320.0
                ),
                scope=_DEFERRED_WAIT,
            ),
        )
        blocking_pass = (*_wait_pass_opens(WaitKind.BLOCKING), _pass_start())

        assert _written(_snapshot(300.0), after=(*_SONARR_SCAN_DONE, *deferred_pass, *blocking_pass)) == (
            f"{_TS} INFO [sonarr › wait] still waiting downloading=2 importing=1 not_polled=0 elapsed_s=300.00\n"
        )


class TestTheConsole:
    """The console without a live display writes the log file's lines as it gets them."""

    def test_the_console_writes_the_log_file_lines_but_not_the_notes_for_the_file(self, tmp_path: Path) -> None:
        console = io.StringIO()
        console_renderer = PlainRenderer(console)
        log_renderer = FileLogRenderer(str(tmp_path))
        for event in (
            PearlarrStarted(version="v1.4.2", data_dir="/config"),
            ScopeOpened(scope=_BOOT, label="boot"),
            BootStepStarted(scope=_STEP, label="Reading config"),
            BootStepFinished(
                scope=_STEP, label="Reading config", outcome=OutcomeKind.IMPORTED, detail=None, elapsed_s=0.02
            ),
            Diagnostic(
                severity=Severity.INFO,
                message="Config schema v6 -> v7: no functional changes",
                origin="Pearlarr",
                file_only=True,
            ),
        ):
            console_renderer.handle(event, _EPOCH)
            log_renderer.handle(event, _EPOCH)
        log_renderer.close()

        started = f"{_TS} INFO [run] Pearlarr started version=v1.4.2 data_dir=/config\n"
        config_read = f"{_TS} INFO [boot › Reading config] done outcome=ok elapsed_s=0.02\n"
        file_note = f"{_TS} INFO [Pearlarr] Config schema v6 -> v7: no functional changes during=boot\n"
        assert (console.getvalue(), (tmp_path / "Pearlarr.log").read_text(encoding="utf-8")) == (
            started + config_read,
            started + config_read + file_note,
        )

    def test_a_console_line_is_flushed_as_it_is_written(self) -> None:
        # A piped console or a container's log would lag behind the run otherwise.
        piped = io.BytesIO()
        # newline="" keeps Windows from writing "\r\n" for the line's end.
        console = io.TextIOWrapper(piped, encoding="utf-8", newline="")
        renderer = PlainRenderer(console)

        renderer.handle(PearlarrStarted(version="v1.4.2", data_dir="/config"), _EPOCH)

        assert piped.getvalue() == f"{_TS} INFO [run] Pearlarr started version=v1.4.2 data_dir=/config\n".encode()


def _pin_mtime(path: Path, when: datetime) -> None:
    """Set `path`'s mtime (and atime) to `when`, so its rotation stamp is deterministic."""

    stamp = when.timestamp()
    os.utime(path, (stamp, stamp))


def _make_backup(folder: Path, name: str, age_days: float) -> Path:
    """A backup in `folder` named `name`, last written `age_days` ago."""

    path = folder / name
    path.write_text("an earlier run\n", encoding="utf-8")
    _pin_mtime(path, datetime.now() - timedelta(days=age_days))
    return path


def _old_backups(folder: Path, count: int) -> list[Path]:
    """`count` backups in `folder` from hourly runs starting 2025-01-01, oldest first."""

    backups: list[Path] = []
    for hour in range(count):
        when = datetime(2025, 1, 1) + timedelta(hours=hour)
        path = folder / f"Pearlarr.log.{when:%Y-%m-%d_%H%M%S}"
        path.write_text("an earlier run\n", encoding="utf-8")
        _pin_mtime(path, when)
        backups.append(path)
    return backups


def _scheduled_run(renderer: FileLogRenderer, number: int) -> None:
    """Begin scheduled run `number` and write its first line."""

    renderer.begin_run()
    renderer.handle(ScheduledRunStarted(number=number), _EPOCH)


def _log_folder(folder: Path) -> dict[str, str]:
    """Each file in the log folder by name, with what it holds."""

    return {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()}


class _OneFileHeldOpen:
    """Stands in for `os.remove`, refusing the first file it is asked to delete.

    Windows refuses to delete a file another program holds open, which a test can't arrange for real. Refusing
    whichever file comes first keeps the test from depending on the order a folder lists its files in.
    """

    def __init__(self) -> None:
        self.held: Path | None = None
        self._remove = os.remove

    def __call__(self, path: str) -> None:
        if self.held is None:
            self.held = Path(path)
        if Path(path) == self.held:
            raise PermissionError(
                errno.EACCES, "The process cannot access the file because it is being used by another process", path
            )
        self._remove(path)


class TestTheLogFile:
    """Each run writes Pearlarr.log and turns the last run's log into a dated backup; old backups are pruned."""

    def test_each_run_turns_the_last_runs_log_into_a_backup_named_for_when_it_was_written(self, tmp_path: Path) -> None:
        log = tmp_path / "Pearlarr.log"
        renderer = FileLogRenderer(str(tmp_path))

        _scheduled_run(renderer, 1)
        _pin_mtime(log, datetime(2026, 1, 1, 10, 0, 0))
        _scheduled_run(renderer, 2)
        _pin_mtime(log, datetime(2026, 1, 2, 11, 30, 15))
        _scheduled_run(renderer, 3)
        renderer.close()

        assert _log_folder(tmp_path) == {
            "Pearlarr.log": f"{_TS} INFO [run] scheduled run started number=3\n",
            "Pearlarr.log.2026-01-01_100000": f"{_TS} INFO [run] scheduled run started number=1\n",
            "Pearlarr.log.2026-01-02_113015": f"{_TS} INFO [run] scheduled run started number=2\n",
        }

    def test_backups_written_in_the_same_second_are_numbered(self, tmp_path: Path) -> None:
        log = tmp_path / "Pearlarr.log"
        renderer = FileLogRenderer(str(tmp_path))
        same_second = datetime(2026, 1, 1, 10, 0, 0)

        _scheduled_run(renderer, 1)
        _pin_mtime(log, same_second)
        _scheduled_run(renderer, 2)
        _pin_mtime(log, same_second)
        _scheduled_run(renderer, 3)
        _pin_mtime(log, same_second)
        _scheduled_run(renderer, 4)
        renderer.close()

        assert _log_folder(tmp_path) == {
            "Pearlarr.log": f"{_TS} INFO [run] scheduled run started number=4\n",
            "Pearlarr.log.2026-01-01_100000": f"{_TS} INFO [run] scheduled run started number=1\n",
            "Pearlarr.log.2026-01-01_100000.1": f"{_TS} INFO [run] scheduled run started number=2\n",
            "Pearlarr.log.2026-01-01_100000.2": f"{_TS} INFO [run] scheduled run started number=3\n",
        }

    def test_a_run_that_writes_nothing_leaves_the_last_runs_log_in_place(self, tmp_path: Path) -> None:
        # Started with --log-level WARNING, a run with nothing to warn about writes no line at all.
        renderer = FileLogRenderer(str(tmp_path))
        renderer.set_level(logging.WARNING)
        _scheduled_run(renderer, 1)
        renderer.handle(
            Diagnostic(
                severity=Severity.WARNING,
                message="SeaDex request failed (HTTP 503) - affected titles are not checked this run",
                origin="Pearlarr",
            ),
            _EPOCH,
        )

        _scheduled_run(renderer, 2)

        assert _log_folder(tmp_path) == {
            "Pearlarr.log": (
                f"{_TS} WARNING [Pearlarr] SeaDex request failed (HTTP 503) - affected titles are not checked "
                "this run\n"
            ),
        }

    def test_a_line_written_before_the_first_run_joins_the_last_log_in_one_backup(self, tmp_path: Path) -> None:
        # The log file is set up before the run begins, and a bad level is reported in between.
        log = tmp_path / "Pearlarr.log"
        log.write_text("an earlier run\n", encoding="utf-8")
        renderer = FileLogRenderer(str(tmp_path))

        renderer.handle(
            Diagnostic(
                severity=Severity.CRITICAL,
                message="Invalid log level 'VERBOSE' - defaulting to 'INFO'",
                origin="Pearlarr",
            ),
            _EPOCH,
        )
        _pin_mtime(log, datetime(2026, 1, 1, 10, 0, 0))
        _scheduled_run(renderer, 1)
        renderer.close()

        assert _log_folder(tmp_path) == {
            "Pearlarr.log": f"{_TS} INFO [run] scheduled run started number=1\n",
            "Pearlarr.log.2026-01-01_100000": (
                f"an earlier run\n{_TS} CRITICAL [Pearlarr] Invalid log level 'VERBOSE' - defaulting to 'INFO'\n"
            ),
        }

    def test_a_reopened_file_log_renderer_appends_after_close(self, tmp_path: Path) -> None:
        renderer = FileLogRenderer(str(tmp_path))
        renderer.handle(PearlarrStarted(version="one", data_dir="/d"), _EPOCH)
        renderer.close()
        renderer.handle(PearlarrStarted(version="two", data_dir="/d"), _EPOCH)
        renderer.close()

        # Reopen without a pending rotation appends - never a silent truncate.
        content = (tmp_path / "Pearlarr.log").read_text(encoding="utf-8")
        assert "one" in content
        assert "two" in content
        assert list(tmp_path.glob("Pearlarr.log.*")) == []

    @pytest.mark.parametrize(
        ("backups", "left", "oldest_left"),
        [
            pytest.param(299, 300, "Pearlarr.log.2025-01-01_000000", id="under-the-cap"),
            pytest.param(500, 500, "Pearlarr.log.2025-01-01_010000", id="over-the-cap"),
        ],
    )
    def test_a_rotation_keeps_the_newest_500_backups(
        self, tmp_path: Path, backups: int, left: int, oldest_left: str
    ) -> None:
        _old_backups(tmp_path, backups)
        (tmp_path / "Pearlarr.log").write_text("the last run\n", encoding="utf-8")
        renderer = FileLogRenderer(str(tmp_path))

        _scheduled_run(renderer, 1)
        renderer.close()

        names = sorted(path.name for path in tmp_path.glob("Pearlarr.log.*"))
        assert (len(names), names[0]) == (left, oldest_left)

    def test_a_backup_that_cannot_be_deleted_does_not_stop_the_run_writing_its_log(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        oldest = _old_backups(tmp_path, 500)[0]
        (tmp_path / "Pearlarr.log").write_text("the last run\n", encoding="utf-8")
        held_open = _OneFileHeldOpen()
        monkeypatch.setattr(os, "remove", held_open)
        renderer = FileLogRenderer(str(tmp_path))

        _scheduled_run(renderer, 1)
        renderer.close()

        assert (held_open.held, (tmp_path / "Pearlarr.log").read_text(encoding="utf-8")) == (
            oldest,
            f"{_TS} INFO [run] scheduled run started number=1\n",
        )

    def test_retention_deletes_the_backups_older_than_its_days(self, tmp_path: Path) -> None:
        # At a warning level a quiet run writes nothing, so the log of the last run that did can be old by now.
        live = tmp_path / "Pearlarr.log"
        live.write_text("the last run\n", encoding="utf-8")
        _pin_mtime(live, datetime.now() - timedelta(days=30))
        _make_backup(tmp_path, "Pearlarr.log.2025-01-01_000000", age_days=30)
        young = _make_backup(tmp_path, "Pearlarr.log.2026-01-01_000000", age_days=1)

        FileLogRenderer(str(tmp_path)).apply_retention_days(14)

        assert set(tmp_path.iterdir()) == {live, young}

    def test_a_backup_that_cannot_be_deleted_does_not_stop_retention_deleting_the_rest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Two old backups: whichever is tried first is held open, and the other must still go.
        _make_backup(tmp_path, "Pearlarr.log.2025-01-01_000000", age_days=30)
        _make_backup(tmp_path, "Pearlarr.log.2025-01-02_000000", age_days=29)
        held_open = _OneFileHeldOpen()
        monkeypatch.setattr(os, "remove", held_open)

        FileLogRenderer(str(tmp_path)).apply_retention_days(14)

        assert list(tmp_path.iterdir()) == [held_open.held]

    def test_backups_are_found_when_the_log_dir_contains_glob_metacharacters(self, tmp_path: Path) -> None:
        weird = tmp_path / "logs [seedbox]"
        weird.mkdir()
        renderer = FileLogRenderer(str(weird))
        old_backup = _make_backup(weird, "Pearlarr.log.2025-01-01_000000", age_days=30)

        renderer.apply_retention_days(14)

        assert not old_backup.exists()

    def test_every_line_is_on_disk_as_soon_as_it_is_written(self, tmp_path: Path) -> None:
        # A crash loses nothing the run already logged.
        renderer = FileLogRenderer(str(tmp_path))

        renderer.handle(PearlarrStarted(version="v1.4.2", data_dir="/config"), _EPOCH)

        assert (tmp_path / "Pearlarr.log").read_text(encoding="utf-8") == (
            f"{_TS} INFO [run] Pearlarr started version=v1.4.2 data_dir=/config\n"
        )
        renderer.close()

    def test_probe_leaves_no_file_behind_and_keeps_existing_content(self, tmp_path: Path) -> None:
        renderer = FileLogRenderer(str(tmp_path))
        renderer.probe()
        assert not (tmp_path / "Pearlarr.log").exists()  # the probe's own file is removed

        (tmp_path / "Pearlarr.log").write_text("previous run\n", encoding="utf-8")
        renderer.probe()
        assert (tmp_path / "Pearlarr.log").read_text(encoding="utf-8") == "previous run\n"

    def test_the_log_file_is_utf_8(self, tmp_path: Path) -> None:
        # Only CI's Windows job fails without it: elsewhere the default encoding is UTF-8 already.
        renderer = FileLogRenderer(str(tmp_path))

        renderer.handle(ItemStarted(arr=Arr.SONARR, index=3, total=182, title="Pokémon Horizons: The Series"), _EPOCH)
        renderer.close()

        assert (tmp_path / "Pearlarr.log").read_text(encoding="utf-8") == (
            f'{_TS} INFO [scan] item arr=sonarr index=3 total=182 name="Pokémon Horizons: The Series"\n'
        )


_WHEN = datetime.fromtimestamp(_EPOCH)
_TITLE_SCOPE = ScopeId(ScopeKind.TITLE, 2)


def _format(event: Event, *events_before: Event) -> str | None:
    """The REAL plain renderer's rendering of one event (None = wrote nothing).

    Goldens pin the shipping `PlainRenderer` path - not a parallel formatter -
    so an assembly change in `_GrammarRenderer._render` moves these bytes. Context
    events render and advance the open scopes first (their output is discarded via the stream mark).
    The DEBUG threshold admits every line, matching the old unthresholded
    `format_line`. The trailing newline is the renderer's write framing, not part
    of the line.
    """

    stream = io.StringIO()
    renderer = PlainRenderer(stream)
    renderer.set_level(logging.DEBUG)
    for before in events_before:
        renderer.handle(before, _EPOCH)
    mark = len(stream.getvalue())
    renderer.handle(event, _EPOCH)
    text = stream.getvalue()[mark:]
    return text.removesuffix("\n") if text else None


def _open_title_scope_events() -> tuple[Event, Event, Event]:
    return (
        ScanStarted(arr=Arr.SONARR, total=182),
        ItemStarted(arr=Arr.SONARR, index=3, total=182, title="Frieren"),
        ScopeOpened(scope=_TITLE_SCOPE, label="Frieren: Beyond Journey's End"),
    )


def _summary_ready() -> ArrRunSummaryReady:
    stats = ArrRunStats(checked=182, up_to_date=161, unchanged=14)
    stats.downloading = 1
    stats.grabbed.append(
        GrabbedRow(
            title="Frieren: Beyond Journey's End",
            coverage="S01 E01-E28",
            url="https://releases.moe/154587",
            name="[SubsPlease] Sousou no Frieren",
            group="SubsPlease",
        ),
    )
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
    return ArrRunSummaryReady(
        ArrRunSummary(
            arr=Arr.SONARR,
            dry_run_note=None,
            grabbed_count=1,
            tally=ArrRunTally.from_stats(stats),
            wait_mode_on=True,
            warnings=2,
            errors=0,
            elapsed_s=401.0,
            tip=NeedsActionCause.PRIVATE_ONLY,
        ),
    )


def _json_lines(events: list[Event]) -> list[dict[str, Json]]:
    stream = io.StringIO()
    renderer = JsonRenderer(stream)
    for event in events:
        renderer.handle(event, _EPOCH)
    lines: list[dict[str, Json]] = []
    for raw in stream.getvalue().splitlines():
        payload: Json = json.loads(raw)
        assert is_json_obj(payload)
        lines.append(dict[str, Json](payload))
    return lines


def test_json_emits_one_object_per_event_with_stable_key_order() -> None:
    (payload,) = _json_lines([PearlarrStarted(version="v1.0.0", data_dir="/data")])
    assert list(payload) == ["schema_version", "time", "event", "level", "message", "component", "version", "data_dir"]
    assert payload["schema_version"] == 1
    assert payload["event"] == "pearlarr_started"
    assert payload["level"] == "INFO"
    assert payload["message"] == "Pearlarr started"
    assert payload["component"] == "run"


def test_json_time_carries_a_utc_offset() -> None:
    (payload,) = _json_lines([PearlarrStarted(version="", data_dir="/d")])
    time_value = payload["time"]
    assert isinstance(time_value, str)
    offset_part = time_value[10:]
    assert "T" in time_value
    assert "+" in offset_part or "-" in offset_part


def test_json_diagnostic_shape_with_position_and_trace() -> None:
    try:
        raise ValueError("x")
    except ValueError as exc:
        trace = CapturedTrace.from_exception(exc)
    events: list[Event] = [
        *_open_title_scope_events(),
        Diagnostic(severity=Severity.WARNING, message="rate limited", origin="anilist", trace=trace),
    ]
    payloads = _json_lines(events)
    diag = payloads[-1]
    assert list(diag) == [
        "schema_version",
        "time",
        "event",
        "level",
        "message",
        "component",
        "origin",
        "during",
        "exc",
    ]
    assert diag["level"] == "WARNING"
    assert diag["origin"] == "anilist"
    assert diag["component"] == "anilist"  # a Diagnostic's component equals its origin
    assert "placed" not in diag
    exc_text = diag["exc"]
    assert isinstance(exc_text, str)
    assert "ValueError" in exc_text


def test_json_includes_scope_boundaries_but_not_ephemerals() -> None:
    events: list[Event] = [
        ScopeOpened(scope=_TITLE_SCOPE, label="Frieren"),
        BootStepStarted(scope=_STEP, label="x"),
        WaitProgress(snapshot=WaitSnapshot(torrents=(), elapsed_s=1.0)),
        ScopeClosed(scope=_TITLE_SCOPE),
        ArrRunFinished(arr=Arr.SONARR),
    ]
    payloads = _json_lines(events)
    assert [p["event"] for p in payloads] == ["scope_opened", "scope_closed", "arr_run_finished"]
    assert payloads[0]["kind"] == "title"
    assert payloads[0]["label"] == "Frieren"


def test_json_summary_carries_nested_record_arrays() -> None:
    (payload,) = _json_lines([_summary_ready()])
    assert payload["event"] == "arr_run_summary"
    assert payload["checked"] == 182
    needs = payload["needs_action_records"]
    assert is_json_list(needs)
    first_need = needs[0]
    assert is_json_obj(first_need)
    assert first_need["cause"] == "private_only"
    assert first_need["reason"] == "private tracker"
    added = payload["grabbed_records"]
    assert is_json_list(added)
    first_added = added[0]
    assert is_json_obj(first_added)
    assert first_added["group"] == "SubsPlease"
    assert first_added["torrent"] == "[SubsPlease] Sousou no Frieren"


def test_json_wait_pass_values_are_blocking_and_deferred() -> None:
    payloads = _json_lines([WaitStarted(total=1, progress_line_s=300.0, kind=kind) for kind in WaitKind])
    assert [payload["wait_pass"] for payload in payloads] == ["blocking", "deferred"]


def test_json_release_skipped_reasons_are_the_skip_reason_names() -> None:
    payloads = _json_lines([ReleaseSkipped(group="G", tracker="Nyaa", reason=reason) for reason in SkipReason])
    assert [payload["reason"] for payload in payloads] == [
        "private_only",
        "unsupported_tracker",
        "tracker_not_selected",
        "misnumbered",
        "episode_titles_contradict",
        "placed_elsewhere",
        "placement_input_unread",
        "aired_only",
    ]


def test_json_summary_carries_held_by_cap_only_when_the_run_held_titles() -> None:
    (quiet,) = _json_lines([SUMMARY_MINIMAL])
    assert "held_by_cap" not in quiet

    stats = ArrRunStats(checked=3)
    stats.held_by_cap = 2
    summary = ArrRunSummaryReady(
        ArrRunSummary(
            arr=Arr.SONARR,
            dry_run_note=None,
            grabbed_count=1,
            tally=ArrRunTally.from_stats(stats),
            wait_mode_on=False,
            warnings=0,
            errors=0,
            elapsed_s=None,
            tip=None,
        ),
    )
    (payload,) = _json_lines([summary])
    assert payload["held_by_cap"] == 2


def test_json_events_in_a_scope_carry_their_scope_path() -> None:
    events: list[Event] = [
        *_open_title_scope_events(),
        TitleHeader(state=TitleState.CHECKING, title="Frieren", scope=_TITLE_SCOPE),
    ]
    payloads = _json_lines(events)
    header = payloads[-1]
    assert header["event"] == "title_header"
    assert header["path"] == "sonarr › [3/182] Frieren › title"


def _exemplars() -> list[Event]:
    """One exemplar of EVERY union member (pinned against the union itself below)."""

    try:
        raise ValueError("x")
    except ValueError as exc:
        trace = CapturedTrace.from_exception(exc)
    return [
        PearlarrStarted(version="v1.0.0", data_dir="/d"),
        ScheduledRunStarted(number=1),
        NextRunScheduled(at=_WHEN.astimezone()),
        ScopeOpened(scope=_TITLE_SCOPE, label="T"),
        ScopeClosed(scope=_TITLE_SCOPE),
        BootStepStarted(scope=_STEP, label="Reading config"),
        BootStepProgressed(scope=_STEP, fraction=0.5),
        BootStepSlow(scope=_STEP, label="Reading config"),
        BootStepFinished(
            scope=_STEP,
            label="Reading config",
            outcome=OutcomeKind.IMPORTED,
            detail=None,
            elapsed_s=0.1,
        ),
        BootReady(elapsed_s=7.0),
        ScanStarted(arr=Arr.SONARR, total=1),
        ItemStarted(arr=Arr.SONARR, index=1, total=1, title="T"),
        TitleHeader(state=TitleState.CHECKING, title="T"),
        TitleDetail(label="status", value=StyledValue("no suitable releases")),
        TitleRow(state=TitleState.IGNORED, label="AniList #1"),
        ReleaseSkipped(group="G", tracker="AB", reason=SkipReason.PRIVATE_ONLY),
        GrabFailed(group="G", url="u", error="e"),
        GrabAction(status=GrabStatus.GRABBING, groups=(), grabbed=(), in_qbit=()),
        CapReached(cap=25),
        ScanFinished(arr=Arr.SONARR),
        _summary_ready(),
        WaitStarted(total=1, progress_line_s=300.0, kind=WaitKind.BLOCKING),
        WaitProgress(snapshot=WaitSnapshot(torrents=(), elapsed_s=1.0)),
        RowFinished(label="T", outcome=Outcome.IMPORTED, files=1, waited_s=1.0),
        WaitFinished(imported=1, left=0, failed=0, elapsed_s=1.0, in_progress=0, kind=WaitKind.BLOCKING),
        ArrRunFinished(arr=Arr.SONARR),
        Diagnostic(severity=Severity.INFO, message="m", origin="app", trace=trace),
        PathsShown(
            data_dir="/d", config="/d/config.yml", cache="/d/cache.db", mappings_db="/d/mappings.db", log_dir="/d/logs"
        ),
        StarterConfigWritten(path="/d/config.yml"),
        ConfigValidated(
            path="/d/config.yml",
            migration_notes=("folded X",),
            sonarr_missing_keys=(),
            radarr_missing_keys=("radarr.api_key",),
            qbit_configured=False,
        ),
        ConfigUpToDate(path="/d/config.yml"),
        ConfigMigrated(path="/d/config.yml", backup_path="/d/config.yml.bak", notes=("folded X",)),
        EffectiveConfigShown(path="/d/config.yml", config={"sonarr": {"url": "http://s", "api_key": "REDACTED"}}),
        CacheBackedUp(backup_path="/d/cache.backup.db"),
        CacheRestored(backup_path="/d/cache.backup.db"),
        CacheRemoved(path="/d/cache.db"),
        CacheStatsReported(
            entries=1,
            anilist_meta=1,
            sonarr_parse=1,
            pending_imports=0,
            guard_facts=0,
            tvdb_orders=0,
            scene_mappings=0,
            size_bytes=4096,
        ),
        CacheIntegrityReported(result="ok"),
    ]


_JSON_ENVELOPE_KEYS = frozenset(
    {
        "schema_version",
        "time",
        "event",
        "level",
        "message",
        "component",
        "origin",
        "path",
        "exc",
        "needs_action_records",
        "grabbed_records",
    }
)


def test_no_fact_field_key_can_collide_with_the_json_envelope() -> None:
    """A `Field` key that collides with an envelope member would silently clobber it in every JSON line.

    `JsonRenderer` writes fact fields straight into the envelope dict, and every
    `Field` key in `line_renderers.py` is a string literal, so this AST canary pins the
    disjointness for current and future field vocabulary.
    """

    import ast
    import inspect

    tree = ast.parse(inspect.getsource(line_renderers))
    offenders: list[str] = []
    keys: list[str] = []
    for node in ast.walk(tree):
        match node:
            case ast.Call(func=ast.Name(id="Field"), args=[first, *_]):
                # Literal keys check directly. A plain Name is a loop variable fed
                # by in-file tuple literals (collected below). Anything fancier is
                # flagged - the canary must never go silently blind.
                match first:
                    case ast.Constant(value=str(key)):
                        keys.append(key)
                    case ast.Name():
                        pass
                    case _:
                        offenders.append(f"unrecognized Field key expression at line {node.lineno}")
            case ast.Tuple(elts=[ast.Constant(value=str(key)), _]):
                # ("downloading", tally.downloading)-style pairs feeding the Field loops.
                keys.append(key)
            case _:
                pass
    assert keys, "the canary went blind: no Field keys found"
    collisions = sorted(set(keys) & _JSON_ENVELOPE_KEYS)
    assert not offenders, "; ".join(offenders)
    assert not collisions, f"json envelope collisions: {collisions}"


# Events with no text-line form: pure boundaries + per-event-fact-less ephemera
# (WaitProgress's text form is the grammar renderers' throttled progress line, tested above),
# plus the effective-config document (its config object has no logfmt line form).
_TEXT_SILENT = {
    ScopeOpened,
    ScopeClosed,
    BootStepStarted,
    BootStepProgressed,
    WaitProgress,
    ScanFinished,
    ArrRunFinished,
    EffectiveConfigShown,
}
# Events the json stream drops: ephemera (json keeps the boundaries).
_JSON_SILENT = {BootStepStarted, BootStepProgressed, BootStepSlow, WaitProgress}


def test_every_event_type_has_a_decided_form_on_both_renderers() -> None:
    exemplars = _exemplars()
    members: set[object] = set(get_args(Event.__value__))
    assert {type(event) for event in exemplars} == members  # the sweep can't rot

    for event in exemplars:
        text = _format(event)
        assert (text is None) == (type(event) in _TEXT_SILENT), type(event).__name__

        stream = io.StringIO()
        JsonRenderer(stream).handle(event, _EPOCH)
        assert (stream.getvalue() == "") == (type(event) in _JSON_SILENT), type(event).__name__


def test_skip_sets_are_event_members_pinned_to_their_current_membership() -> None:
    """The source skip sets are hand-maintained subsets of the Event union.

    (a) A renamed/removed event breaks the subset check loudly (import still
    succeeds, but get_args no longer holds it). (b) The exact membership is
    pinned, so adding or dropping a skip is a conscious, reviewed change - not
    a silent behavior shift.
    """

    union_members: set[object] = set(get_args(Event.__value__))
    assert union_members >= _TEXT_SKIP
    assert union_members >= _JSON_SKIP
    assert {ScopeOpened, ScopeClosed, ScanFinished, ArrRunFinished, EffectiveConfigShown} == _TEXT_SKIP
    assert {BootStepSlow} == _JSON_SKIP


def test_json_set_level_applies_the_raw_configured_level() -> None:
    # Raw S4 semantics: DEBUG lowers the floor, WARNING raises it past INFO.
    stream = io.StringIO()
    renderer = JsonRenderer(stream)
    renderer.set_level(logging.DEBUG)
    renderer.handle(Diagnostic(severity=Severity.DEBUG, message="verbose", origin="httpx"), _EPOCH)
    assert "verbose" in stream.getvalue()

    quiet = io.StringIO()
    quiet_renderer = JsonRenderer(quiet)
    quiet_renderer.set_level(logging.WARNING)
    quiet_renderer.handle(Diagnostic(severity=Severity.INFO, message="routine", origin="app"), _EPOCH)
    assert quiet.getvalue() == ""


def test_json_summary_admission_is_data_dependent_at_a_warning_threshold() -> None:
    stream = io.StringIO()
    renderer = JsonRenderer(stream)
    renderer.set_level(logging.WARNING)
    renderer.handle(_summary_ready(), _EPOCH)
    assert "arr_run_summary" in stream.getvalue()  # needs-action content admits

    quiet = io.StringIO()
    quiet_renderer = JsonRenderer(quiet)
    quiet_renderer.set_level(logging.WARNING)
    quiet_renderer.handle(SUMMARY_MINIMAL, _EPOCH)
    assert quiet.getvalue() == ""  # nothing actionable: the routine summary drops
