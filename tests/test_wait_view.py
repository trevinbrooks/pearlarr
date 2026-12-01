# pyright: strict
"""Tests for the wait-pass narrator (`wait_view`).

The wait pass pushes one immutable `WaitSnapshot` per poll. The view
side is a single narrator (`HubWaitView`) that turns those pushes into
hub events - rendering lives behind the hub (WaitRegion for the console, the
line renderers for file/plain/json, pinned in test_output_wait_region /
test_output_line_renderers). These pin the narrator's event grammar (lazy open,
finished-row dedup + exact field mapping, the close tally), the `make_wait_view`
setup (`wants_download_progress` + the progress line interval), the pure `newly_finished` helper,
and the no-throw contract.
"""

import io
import logging
from dataclasses import dataclass

import pytest
from rich.console import Console

from pearlarr.log import RichConsoleHandler
from pearlarr.output import (
    Event,
    Phase,
    RowFinished,
    ScopeClosed,
    ScopeOpened,
    TorrentView,
    WaitFinished,
    WaitKind,
    WaitProgress,
    WaitSnapshot,
    WaitStarted,
)
from pearlarr.wait_types import NO_HAND_IMPORT_FILES, LeftForHandImport, Outcome
from pearlarr.wait_view import HubWaitView, WaitView, make_wait_view

from .builders import files_left_for_hand_import, make_logger
from .fakes import CaptureHandler, install_recording_hub


def _quiet_logger(name: str = "wait-narrator-test") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.propagate = False
    logger.addHandler(logging.NullHandler())
    return logger


def _downloading(key: str, label: str, frac: float = 0.5) -> TorrentView:
    return TorrentView(key=key, label=label, phase=Phase.DOWNLOADING, fraction=frac)


@dataclass(frozen=True, slots=True)
class _Torrent:
    """A torrent a pass waits on, and the rows its snapshots show for it."""

    key: str
    label: str

    def downloading(self) -> TorrentView:
        """Its row while qBittorrent is still downloading it."""

        return TorrentView(key=self.key, label=self.label, phase=Phase.DOWNLOADING)

    def finished(
        self,
        outcome: Outcome,
        *,
        waited_s: float = 0.0,
        files: int | None = None,
        left_for_hand_import: LeftForHandImport = NO_HAND_IMPORT_FILES,
    ) -> TorrentView:
        """Its row once the pass ended it `waited_s` in, with the files it imported or left for a hand import."""

        return TorrentView(
            key=self.key,
            label=self.label,
            phase=Phase.FINISHED,
            outcome=outcome,
            import_done=files,
            import_total=files,
            phase_elapsed_s=waited_s,
            left_for_hand_import=left_for_hand_import,
        )


FRIEREN = _Torrent("h1", "Frieren · SubsPlease")
BOCCHI = _Torrent("h2", "Bocchi the Rock! · Okay-Subs")
DANDADAN = _Torrent("h3", "Dandadan · Erai-raws")
SPY_FAMILY = _Torrent("h4", "Spy x Family · ToonsHub")


def _first_snapshot(*torrents: _Torrent) -> WaitSnapshot:
    """The snapshot a pass pushes before its first poll: every row not polled yet, at 0 s."""

    return WaitSnapshot(tuple(TorrentView(key=torrent.key, label=torrent.label) for torrent in torrents))


def _view(kind: WaitKind) -> WaitView:
    """The view a pass of `kind` makes on plain or json logs, polling every 30 s with a progress line every 300 s."""

    return make_wait_view(make_logger(), poll_s=30, progress_line_interval=300, kind=kind)


def _console(*, terminal: bool, width: int = 100) -> Console:
    return Console(file=io.StringIO(), force_terminal=terminal, legacy_windows=False, width=width)


def _logger_writing_to(console: Console | None) -> logging.Logger:
    """A logger with a rich console handler over `console`, or with none, as plain and json logs have."""

    logger = logging.getLogger("wait-view-console")
    logger.handlers.clear()
    if console is not None:
        logger.addHandler(RichConsoleHandler(console))
    return logger


class TestTheViewsSetup:
    """`make_wait_view` sets a pass's view up from the logger's console and the poll and progress line settings."""

    @pytest.mark.parametrize(
        ("console", "reads"),
        [
            pytest.param(_console(terminal=True), True, id="a-live-terminal"),
            pytest.param(_console(terminal=False), False, id="the-rich-console-on-a-pipe-or-a-file"),
            pytest.param(None, False, id="plain-or-json-logs-or-auto-on-a-pipe-with-no-console"),
            pytest.param(_console(terminal=True, width=20), False, id="a-terminal-under-40-columns"),
        ],
    )
    def test_the_pass_reads_download_progress_between_polls_only_for_a_live_terminal(
        self, console: Console | None, reads: bool
    ) -> None:
        # Only the live terminal's rows show a download bar.
        view = make_wait_view(_logger_writing_to(console), poll_s=30, kind=WaitKind.BLOCKING)

        assert view.wants_download_progress is reads

    @pytest.mark.parametrize(
        ("poll_s", "progress_line_s"),
        [
            pytest.param(30, 300.0, id="polled-every-30s"),
            pytest.param(600, 600.0, id="polled-every-600s"),
        ],
    )
    def test_progress_lines_come_at_the_set_interval_but_never_more_often_than_the_polls(
        self, poll_s: int, progress_line_s: float
    ) -> None:
        recording = install_recording_hub()
        view = make_wait_view(make_logger(), poll_s=poll_s, progress_line_interval=300, kind=WaitKind.BLOCKING)

        view.update(_first_snapshot(FRIEREN))

        (started,) = recording.of_type(WaitStarted)
        assert started.progress_line_s == progress_line_s


class TestWhatEachSnapshotSends:
    """The first snapshot opens the wait, and each snapshot goes out as progress after the rows it first shows finished."""

    def test_the_wait_opens_once_on_the_first_snapshot_counting_its_rows(self) -> None:
        recording = install_recording_hub()
        view = _view(WaitKind.BLOCKING)
        first = _first_snapshot(FRIEREN, BOCCHI)
        poll = WaitSnapshot((FRIEREN.downloading(), BOCCHI.downloading()), elapsed_s=0.8)

        view.update(first)
        view.update(poll)

        (opened,) = recording.of_type(ScopeOpened)
        assert recording.events == [
            opened,
            WaitStarted(total=2, progress_line_s=300.0, kind=WaitKind.BLOCKING, scope=opened.scope),
            WaitProgress(snapshot=first, scope=opened.scope),
            WaitProgress(snapshot=poll, scope=opened.scope),
        ]

    def test_each_row_is_reported_once_with_how_it_ended_when_a_snapshot_first_shows_it_finished(self) -> None:
        recording = install_recording_hub()
        view = _view(WaitKind.BLOCKING)
        extras = files_left_for_hand_import("Bocchi the Rock! - NCOP.mkv", "Bocchi the Rock! - NCED.mkv")
        # The poll reads each row in turn, so its snapshot comes a little after the rows it ended.
        imported = FRIEREN.finished(Outcome.IMPORTED, waited_s=0.4, files=12)
        unplaced = BOCCHI.finished(Outcome.NOTHING_PLACED, waited_s=0.9, left_for_hand_import=extras)
        view.update(_first_snapshot(FRIEREN, BOCCHI, DANDADAN))

        view.update(WaitSnapshot((imported, unplaced, DANDADAN.downloading()), elapsed_s=1.5))
        # Dandadan still downloading keeps the pass polling.
        view.update(WaitSnapshot((imported, unplaced, DANDADAN.downloading()), elapsed_s=31.2))

        (opened,) = recording.of_type(ScopeOpened)
        assert recording.of_type(RowFinished) == [
            RowFinished(
                label="Frieren · SubsPlease", outcome=Outcome.IMPORTED, files=12, waited_s=0.4, scope=opened.scope
            ),
            RowFinished(
                label="Bocchi the Rock! · Okay-Subs",
                outcome=Outcome.NOTHING_PLACED,
                files=None,
                waited_s=0.9,
                left_for_hand_import=extras,
                scope=opened.scope,
            ),
        ]

    def test_a_snapshots_finished_rows_go_out_before_its_progress(self) -> None:
        recording = install_recording_hub()
        view = _view(WaitKind.BLOCKING)
        view.update(_first_snapshot(FRIEREN))

        view.update(WaitSnapshot((FRIEREN.finished(Outcome.IMPORTED),)))

        assert [type(event) for event in recording.events] == [
            ScopeOpened,
            WaitStarted,
            WaitProgress,
            RowFinished,
            WaitProgress,
        ]


class TestTheTally:
    """Closing the view sends how the pass's rows ended, counted by the kind of outcome, then closes the wait."""

    def test_a_blocking_pass_counts_its_imports_the_rows_it_left_and_its_failures(self) -> None:
        recording = install_recording_hub()
        view = _view(WaitKind.BLOCKING)
        view.update(_first_snapshot(FRIEREN, BOCCHI, DANDADAN, SPY_FAMILY))
        # Every torrent is complete or gone by the first poll, so the pass ends on it.
        view.update(
            WaitSnapshot(
                (
                    FRIEREN.finished(Outcome.IMPORTED),
                    BOCCHI.finished(Outcome.IMPORTED),
                    DANDADAN.finished(Outcome.ATTEMPT_FAILED),
                    SPY_FAMILY.finished(Outcome.GONE),
                ),
                elapsed_s=1.2,
            )
        )

        view.close()

        (opened,) = recording.of_type(ScopeOpened)
        assert recording.events[-2:] == [
            WaitFinished(
                imported=2,
                left=1,
                failed=1,
                elapsed_s=1.2,
                in_progress=0,
                kind=WaitKind.BLOCKING,
                scope=opened.scope,
            ),
            ScopeClosed(scope=opened.scope),
        ]

    def test_a_deferred_pass_counts_the_rows_it_leaves_under_way_as_in_progress(self) -> None:
        recording = install_recording_hub()
        view = _view(WaitKind.DEFERRED)
        view.update(_first_snapshot(FRIEREN, BOCCHI, DANDADAN, SPY_FAMILY))
        # Its one poll ends each row as it stands, and one qBittorrent didn't answer for.
        view.update(
            WaitSnapshot(
                (
                    FRIEREN.finished(Outcome.IMPORT_IN_PROGRESS),
                    BOCCHI.finished(Outcome.AWAITING_IMPORT),
                    DANDADAN.finished(Outcome.STILL_DOWNLOADING),
                    SPY_FAMILY.finished(Outcome.QBITTORRENT_UNREACHABLE),
                ),
                elapsed_s=0.9,
            )
        )

        view.close()

        (opened,) = recording.of_type(ScopeOpened)
        assert recording.events[-2:] == [
            WaitFinished(
                imported=0,
                left=1,
                failed=0,
                elapsed_s=0.9,
                in_progress=3,
                kind=WaitKind.DEFERRED,
                scope=opened.scope,
            ),
            ScopeClosed(scope=opened.scope),
        ]

    def test_a_pass_stopped_before_any_row_ended_counts_nothing_at_the_time_it_stopped(self) -> None:
        # The renderers print nothing for an empty tally, but the wait still closes on each of them.
        recording = install_recording_hub()
        view = _view(WaitKind.BLOCKING)
        view.update(_first_snapshot(FRIEREN))
        view.update(WaitSnapshot((FRIEREN.downloading(),), elapsed_s=0.5))
        # A Ctrl-C before the next poll: the pass pushes the rows as they stand, then closes.
        view.update(WaitSnapshot((FRIEREN.downloading(),), elapsed_s=12.0))

        view.close()

        (opened,) = recording.of_type(ScopeOpened)
        assert recording.events[-2:] == [
            WaitFinished(
                imported=0,
                left=0,
                failed=0,
                elapsed_s=12.0,
                in_progress=0,
                kind=WaitKind.BLOCKING,
                scope=opened.scope,
            ),
            ScopeClosed(scope=opened.scope),
        ]


# --- the narrator's event grammar ------------------------------------------------


class TestHubWaitViewNarration:
    """The narrator's hub-event grammar, pinned through a real recording hub."""

    @staticmethod
    def _view(*, progress_line_s: float = 300.0, kind: WaitKind = WaitKind.BLOCKING) -> HubWaitView:
        return HubWaitView(_quiet_logger(), progress_line_s=progress_line_s, wants_download_progress=True, kind=kind)

    def test_interrupted_finish_still_closes_the_scope(self) -> None:
        # A KeyboardInterrupt inside finish's synchronous dispatch propagates
        # (never swallowed), but the wait scope still closes on the way out
        # (the finally), so the WAIT scope can't leak open behind the unwind.
        recording = install_recording_hub()
        real_emit = recording.hub.emit

        def interrupt_on_finish(event: Event) -> None:
            if isinstance(event, WaitFinished):
                raise KeyboardInterrupt
            real_emit(event)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("pearlarr.wait_view.emit_to_hub", interrupt_on_finish)
            view = self._view()
            view.update(WaitSnapshot((_downloading("h1", "A"),), elapsed_s=5))
            with pytest.raises(KeyboardInterrupt):
                view.close()

        assert recording.of_type(WaitFinished) == []
        assert len(recording.of_type(ScopeClosed)) == 1  # the finally's fallback close


# --- no-throw contract ---------------------------------------------------------


class _FlakyEmit:
    """A fake emit that starts raising after `allow` successful events."""

    def __init__(self, allow: int) -> None:
        self.calls = 0
        self.allow = allow

    def __call__(self, event: Event) -> None:
        self.calls += 1
        if self.calls > self.allow:
            raise RuntimeError("hub boom")


def test_narrator_is_total_when_emission_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # An emission raise must become a debug no-op, never propagate (which
    # would abort the wait pass's loop or the end-of-run cache save).
    monkeypatch.setattr("pearlarr.wait_view.emit_to_hub", _FlakyEmit(allow=3))
    logger = _quiet_logger("wait-narrator-boom")
    logger.setLevel(logging.DEBUG)
    capture = CaptureHandler()
    logger.addHandler(capture)
    view = HubWaitView(logger, progress_line_s=300.0, wants_download_progress=True, kind=WaitKind.BLOCKING)

    view.update(WaitSnapshot((_downloading("h1", "A"),), elapsed_s=5))  # open+start+progress: the 3 allowed
    view.update(WaitSnapshot((_downloading("h1", "A"),), elapsed_s=35))  # progress raises -> swallowed
    view.close()  # finish raises -> swallowed (the fallback scope close too)

    assert [record.levelno for record in capture.records] == [logging.DEBUG, logging.DEBUG]
