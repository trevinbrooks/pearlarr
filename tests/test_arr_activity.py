# pyright: strict
"""The arr-side activity read (`ArrActivityReader`).

The reader asks the arr's history for the records since its checkpoint, from a little over a day before it, as the
two clocks may differ. With no checkpoint it asks from as far back as it reaches. A checkpoint from further back
than that, or one it can't read, has it ask from there too and have every title checked again, since the history it
skips may hide a change. It skips the records it has already seen and names the items a file change touched,
pearlarr's own grabs among them. A failed read names nothing and leaves the checkpoint as it was.

What a run checks again by the read, and stores of it for the next run, is in `test_arr_run_recheck`.
"""

import logging
from datetime import UTC, datetime, timedelta

import pytest

from pearlarr.arr_activity import (
    HISTORY_MAX_LOOKBACK_DAYS,
    ActivityRead,
    ArrActivityReader,
    format_history_date,
    parse_history_date,
)
from pearlarr.arr_models import HistoryRecord
from pearlarr.cache import HistoryCheckpoint
from pearlarr.config import Arr

from .builders import (
    FakeCacheStore,
    make_logger,
)
from .fakes import CaptureHandler

_NOW = datetime(2026, 7, 6, 12, 0, 0, tzinfo=UTC)
"""The time every read runs at."""

_FURTHEST_BACK = "2026-06-06T12:00:00Z"
"""Thirty days before `_NOW`, as far back as a read asks."""

_EARLIER_READ = HistoryCheckpoint("2026-07-06T10:00:00Z", 12)
"""The checkpoint an earlier read left: its newest record, 12, came two hours before `_NOW`."""

_BEYOND_REACH = HistoryCheckpoint("2026-05-27T12:00:00Z", 4)
"""A checkpoint forty days old, from further back than a read reaches."""


def _record(
    record_id: int,
    *,
    item_id: int = 1,
    event: str = "downloadFolderImported",
    date: str = "2026-07-06T10:00:00Z",
    download_id: str | None = None,
    reason: str | None = None,
) -> HistoryRecord:
    """Sonarr's history record `record_id`, by default of a file imported into series `item_id` two hours ago."""

    return HistoryRecord(
        id=record_id,
        date=date,
        item_id=item_id,
        event_type=event,
        download_id=download_id,
        reason=reason,
    )


class _History:
    """Sonarr's history as a read gets it: `records`, or None for a read that fails. `asked_from` holds each date."""

    def __init__(self, records: list[HistoryRecord] | None) -> None:
        self.records = records
        self.asked_from: list[str] = []

    def __call__(self, date: str) -> list[HistoryRecord] | None:
        self.asked_from.append(date)
        return self.records


def _activity_reader(cache: FakeCacheStore | None = None) -> tuple[ArrActivityReader, FakeCacheStore]:
    cache = cache if cache is not None else FakeCacheStore()
    return ArrActivityReader(Arr.SONARR, cache, make_logger()), cache


def _cache_holding(checkpoint: HistoryCheckpoint | None) -> FakeCacheStore:
    """A cache holding `checkpoint` as Sonarr's, or no checkpoint for None."""

    cache = FakeCacheStore()
    if checkpoint is not None:
        cache.put_history_checkpoint(Arr.SONARR, checkpoint)
    return cache


def _reader(cache: FakeCacheStore, *, arr: Arr = Arr.SONARR) -> ArrActivityReader:
    return ArrActivityReader(arr, cache, make_logger())


class TestDateHelpers:
    """`parse_history_date`/`format_history_date` round-trip.

    Naive stamps assume UTC, offsets convert, garbage parses to `None`.
    """

    def test_round_trip(self) -> None:
        assert parse_history_date(format_history_date(_NOW)) == _NOW

    def test_naive_stamp_is_assumed_utc(self) -> None:
        assert parse_history_date("2026-07-06T12:00:00") == _NOW

    def test_offset_stamp_converts_to_utc(self) -> None:
        assert parse_history_date("2026-07-06T14:00:00+02:00") == _NOW

    def test_garbage_is_none(self) -> None:
        assert parse_history_date("not-a-date") is None


class TestWhereAReadAsksFrom:
    """A read asks the history from a day and two hours before its checkpoint, or from as far back as it reaches.

    It asks from as far back as it reaches with no checkpoint, and with one from further back than that or one it
    can't read. Those two have every title checked again in place of naming items.
    """

    @pytest.mark.parametrize(
        ("checkpoint", "asked_from", "every_title_checked_again"),
        [
            pytest.param(_EARLIER_READ, "2026-07-05T08:00:00Z", False, id="checkpoint"),
            pytest.param(None, _FURTHEST_BACK, False, id="no-checkpoint"),
            # Sonarr's clock may run ahead of pearlarr's.
            pytest.param(
                HistoryCheckpoint("2026-07-06T13:00:00Z", 12),
                "2026-07-05T10:00:00Z",
                False,
                id="checkpoint-ahead-of-the-clock",
            ),
            pytest.param(_BEYOND_REACH, _FURTHEST_BACK, True, id="checkpoint-beyond-reach"),
            # Empty, as a record Sonarr sent with no date has. The reader never stores one.
            pytest.param(HistoryCheckpoint("", 12), _FURTHEST_BACK, True, id="checkpoint-with-no-date"),
        ],
    )
    def test_a_read_asks_from_before_its_checkpoint_or_from_as_far_back_as_it_reaches(
        self, checkpoint: HistoryCheckpoint | None, asked_from: str, every_title_checked_again: bool
    ) -> None:
        history = _History([])

        scan = _reader(_cache_holding(checkpoint)).read(history, now=_NOW)

        assert history.asked_from == [asked_from]
        assert scan.rescan_all is every_title_checked_again

    def test_a_read_that_has_every_title_checked_again_names_no_item(self) -> None:
        scan = _reader(_cache_holding(_BEYOND_REACH)).read(_History([_record(5, item_id=3)]), now=_NOW)

        assert scan == ActivityRead(touched=frozenset(), rescan_all=True)


class TestRead:
    """`ArrActivityReader.read` windows/dedups history queries off the stored checkpoint, clamping bad or future dates to a full rescan, and filters touched ids by event type."""

    def test_bootstrap_queries_lookback_window_and_stores_max_id_checkpoint(self) -> None:
        activity, cache = _activity_reader()
        fetch = _History([_record(5, item_id=3), _record(7, item_id=4, date="2026-07-06T11:00:00Z")])

        scan = activity.read(fetch, now=_NOW)

        assert scan.touched == frozenset({3, 4})
        assert scan.rescan_all is False
        assert fetch.asked_from == [format_history_date(_NOW - timedelta(days=HISTORY_MAX_LOOKBACK_DAYS))]
        activity.stage_checkpoint()
        assert cache.get_history_checkpoint(Arr.SONARR) == HistoryCheckpoint("2026-07-06T11:00:00Z", 7)

    def test_id_cursor_dedup_skips_already_seen_records(self) -> None:
        activity, cache = _activity_reader()
        cache.put_history_checkpoint(Arr.SONARR, HistoryCheckpoint(format_history_date(_NOW), 10))
        fetch = _History([_record(9, item_id=1), _record(10, item_id=1), _record(11, item_id=2)])

        assert activity.read(fetch, now=_NOW).touched == frozenset({2})

    def test_checkpoint_beyond_lookback_clamps_and_signals_rescan(self) -> None:
        # A gap the clamp truncates: the un-queried stretch may hide changes,
        # so the scan demands a full re-check while the cursor still advances.
        activity, cache = _activity_reader()
        since = _NOW - timedelta(days=40)
        cache.put_history_checkpoint(Arr.SONARR, HistoryCheckpoint(format_history_date(since), 1))
        fetch = _History([_record(50, item_id=3, date="2026-07-06T09:00:00Z")])

        scan = activity.read(fetch, now=_NOW)

        assert scan.rescan_all is True
        assert scan.touched == frozenset()
        assert fetch.asked_from == [format_history_date(_NOW - timedelta(days=HISTORY_MAX_LOOKBACK_DAYS))]
        activity.stage_checkpoint()
        assert cache.get_history_checkpoint(Arr.SONARR) == HistoryCheckpoint("2026-07-06T09:00:00Z", 50)

    def test_gap_with_empty_window_still_signals_rescan(self) -> None:
        # No fresh records to advance the cursor: coverage stays broken, so the
        # rescan repeats next run until history produces a new stamp.
        activity, cache = _activity_reader()
        since = _NOW - timedelta(days=40)
        stored = HistoryCheckpoint(format_history_date(since), 1)
        cache.put_history_checkpoint(Arr.SONARR, stored)

        scan = activity.read(_History([]), now=_NOW)

        assert scan.rescan_all is True
        activity.stage_checkpoint()
        assert cache.get_history_checkpoint(Arr.SONARR) == stored

    def test_event_type_filtering(self) -> None:
        activity, _ = _activity_reader()
        fetch = _History(
            [
                _record(1, item_id=1, event="grabbed"),
                _record(2, item_id=2, event="episodeFileRenamed"),
                _record(3, item_id=3, event="downloadFailed"),
                _record(4, item_id=4, event="downloadIgnored"),
                _record(5, item_id=5, event="downloadFolderImported"),
                _record(6, item_id=6, event="seriesFolderImported"),
                _record(7, item_id=7, event="movieFolderImported"),
                _record(8, item_id=8, event="episodeFileDeleted"),
                _record(9, item_id=9, event="movieFileDeleted", reason="MissingFromDisk"),
            ],
        )

        assert activity.read(fetch, now=_NOW).touched == frozenset({5, 6, 7, 8, 9})

    def test_upgrade_reason_delete_suppressed_both_casings(self) -> None:
        activity, cache = _activity_reader()
        fetch = _History(
            [
                _record(1, item_id=1, event="episodeFileDeleted", reason="upgrade"),
                _record(2, item_id=2, event="episodeFileDeleted", reason="Upgrade"),
            ],
        )

        assert activity.read(fetch, now=_NOW).touched == frozenset()
        # The window was non-empty, so the cursor still advances on commit.
        activity.stage_checkpoint()
        checkpoint = cache.get_history_checkpoint(Arr.SONARR)
        assert checkpoint is not None
        assert checkpoint.last_id == 2

    @pytest.mark.parametrize(
        ("arr", "event"),
        [(Arr.SONARR, "downloadFolderImported"), (Arr.RADARR, "movieFolderImported")],
    )
    def test_pearlarrs_grab_import_touches_its_item(self, arr: Arr, event: str) -> None:
        # A pending grab of pearlarr's is set up so a re-added filter on pearlarr's grabs fails here: the arr may import
        # only part of a grab.
        cache = FakeCacheStore()
        cache.put_pending_import_row(arr, "beef01", {"infohash": "beef01"})
        activity = ArrActivityReader(arr, cache, make_logger())
        fetch = _History(
            [
                _record(1, item_id=1, event=event, download_id="BEEF01"),  # pending grab
                _record(2, item_id=2, event=event, download_id="cafe00"),  # someone else's grab
            ],
        )

        assert activity.read(fetch, now=_NOW).touched == frozenset({1, 2})

    def test_committed_pearlarrs_grab_import_is_not_touched_again(self) -> None:
        # The committed cursor dedups the overlap's replay, so the next run re-checks nothing.
        activity, cache = _activity_reader()
        cache.put_pending_import_row(Arr.SONARR, "beef01", {"infohash": "beef01"})
        records = [_record(1, item_id=2, download_id="BEEF01")]

        assert activity.read(_History(records), now=_NOW).touched == frozenset({2})
        activity.stage_checkpoint()
        next_run, _ = _activity_reader(cache)
        assert next_run.read(_History(records), now=_NOW).touched == frozenset()

    def test_item_id_zero_dropped(self) -> None:
        activity, _ = _activity_reader()
        fetch = _History([_record(1, item_id=0), _record(2, item_id=6)])

        assert activity.read(fetch, now=_NOW).touched == frozenset({6})

    def test_fetch_failure_fails_open(self) -> None:
        logger = make_logger()
        logger.setLevel(logging.DEBUG)
        capture = CaptureHandler()
        logger.addHandler(capture)
        cache = FakeCacheStore()
        activity = ArrActivityReader(Arr.SONARR, cache, logger)
        try:
            scan = activity.read(_History(None), now=_NOW)
        finally:
            logger.removeHandler(capture)

        assert scan.touched == frozenset()
        assert scan.rescan_all is False
        # The fetch helper (arr_http) owns the operator-facing warning. The reader
        # leaves only a debug line, so one failure never warns twice.
        assert not any(r.levelno == logging.WARNING for r in capture.records)
        assert any(r.levelno == logging.DEBUG for r in capture.records)
        # No pending checkpoint either: commit is a no-op.
        activity.stage_checkpoint()
        assert cache.get_history_checkpoint(Arr.SONARR) is None

    def test_fetch_failure_on_a_gap_keeps_the_gap_detectable(self) -> None:
        # Fail-open beats rescan: nothing this run, but the untouched checkpoint
        # re-detects the gap next run.
        activity, cache = _activity_reader()
        stored = HistoryCheckpoint(format_history_date(_NOW - timedelta(days=40)), 1)
        cache.put_history_checkpoint(Arr.SONARR, stored)

        scan = activity.read(_History(None), now=_NOW)

        assert scan.rescan_all is False
        activity.stage_checkpoint()
        assert cache.get_history_checkpoint(Arr.SONARR) == stored

    def test_empty_response_leaves_checkpoint_unchanged(self) -> None:
        activity, cache = _activity_reader()
        stored = HistoryCheckpoint(format_history_date(_NOW - timedelta(hours=3)), 12)
        cache.put_history_checkpoint(Arr.SONARR, stored)

        assert activity.read(_History([]), now=_NOW).touched == frozenset()
        activity.stage_checkpoint()
        assert cache.get_history_checkpoint(Arr.SONARR) == stored

    def test_stale_only_window_leaves_checkpoint_unchanged(self) -> None:
        activity, cache = _activity_reader()
        stored = HistoryCheckpoint(format_history_date(_NOW - timedelta(hours=3)), 12)
        cache.put_history_checkpoint(Arr.SONARR, stored)

        assert activity.read(_History([_record(11), _record(12)]), now=_NOW).touched == frozenset()
        activity.stage_checkpoint()
        assert cache.get_history_checkpoint(Arr.SONARR) == stored

    def test_empty_date_record_does_not_stash_a_checkpoint(self) -> None:
        # An empty stored date would collapse the next window to the overlap.
        # keep the old cursor and let the id dedup drop the re-delivery.
        activity, cache = _activity_reader()
        stored = HistoryCheckpoint(format_history_date(_NOW - timedelta(hours=3)), 12)
        cache.put_history_checkpoint(Arr.SONARR, stored)

        scan = activity.read(_History([_record(20, item_id=5, date="")]), now=_NOW)

        assert scan.touched == frozenset({5})
        activity.stage_checkpoint()
        assert cache.get_history_checkpoint(Arr.SONARR) == stored
