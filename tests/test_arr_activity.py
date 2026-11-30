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
    ActivityRead,
    ArrActivityReader,
    format_history_date,
    parse_history_date,
)
from pearlarr.arr_models import HistoryRecord
from pearlarr.cache import HistoryCheckpoint
from pearlarr.config import Arr

from .builders import FakeCacheStore, make_logger, pending_import
from .fakes import CaptureHandler

_NOW = datetime(2026, 7, 6, 12, 0, 0, tzinfo=UTC)
"""The time every read runs at."""

_FURTHEST_BACK = "2026-06-06T12:00:00Z"
"""Thirty days before `_NOW`, as far back as a read asks."""

_EARLIER_READ = HistoryCheckpoint("2026-07-06T10:00:00Z", 12)
"""The checkpoint an earlier read left: its newest record, 12, came two hours before `_NOW`."""

_BEYOND_REACH = HistoryCheckpoint("2026-05-27T12:00:00Z", 4)
"""A checkpoint forty days old, from further back than a read reaches."""

_OUR_GRAB = "3e5bd0c4a1f27e98b6d4c0a7f2e1b9d85c3a6f40"
"""The infohash of a torrent pearlarr grabbed."""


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


class TestWhatAReadNames:
    """A read names the item of each record it hasn't seen of a file change there: an import, or a delete.

    A delete an upgrade made doesn't count. An import of pearlarr's own grab does, as the arr may import only part of
    a grab.
    """

    @pytest.mark.parametrize(
        ("arr", "event"),
        [
            pytest.param(Arr.SONARR, "downloadFolderImported", id="sonarr-import-of-a-download"),
            pytest.param(Arr.SONARR, "seriesFolderImported", id="sonarr-import-from-the-series-folder"),
            pytest.param(Arr.SONARR, "episodeFileDeleted", id="sonarr-delete"),
            pytest.param(Arr.RADARR, "movieFolderImported", id="radarr-import"),
            pytest.param(Arr.RADARR, "movieFileDeleted", id="radarr-delete"),
        ],
    )
    def test_an_import_or_a_delete_names_its_item(self, arr: Arr, event: str) -> None:
        reader = _reader(FakeCacheStore(), arr=arr)

        assert reader.read(_History([_record(1, item_id=5, event=event)]), now=_NOW).touched == frozenset({5})

    @pytest.mark.parametrize(
        ("arr", "event"),
        [
            pytest.param(Arr.SONARR, "downloadFolderImported", id="sonarr"),
            pytest.param(Arr.RADARR, "movieFolderImported", id="radarr"),
        ],
    )
    def test_an_import_of_pearlarrs_own_grab_names_its_item(self, arr: Arr, event: str) -> None:
        # Its pending import makes the grab pearlarr's. The arr sends the infohash in upper case.
        cache = FakeCacheStore()
        cache.put_pending_import_row(arr, _OUR_GRAB, pending_import(infohash=_OUR_GRAB).to_json())
        history = _History([_record(1, item_id=5, event=event, download_id=_OUR_GRAB.upper())])

        assert _reader(cache, arr=arr).read(history, now=_NOW).touched == frozenset({5})

    @pytest.mark.parametrize("event", ["grabbed", "episodeFileRenamed", "downloadFailed", "downloadIgnored"])
    def test_an_event_that_changes_no_file_names_nothing(self, event: str) -> None:
        reader = _reader(FakeCacheStore())

        assert reader.read(_History([_record(1, item_id=5, event=event)]), now=_NOW).touched == frozenset()

    def test_a_delete_an_upgrade_made_names_nothing_whatever_the_case(self) -> None:
        # The upgrade's import names the item. Sonarr writes the reason as "Upgrade".
        reader = _reader(FakeCacheStore())
        history = _History(
            [
                _record(1, item_id=1, event="episodeFileDeleted", reason="Upgrade"),
                _record(2, item_id=2, event="episodeFileDeleted", reason="upgrade"),
            ],
        )

        assert reader.read(history, now=_NOW).touched == frozenset()

    def test_a_record_already_seen_is_skipped(self) -> None:
        # Asking from before its checkpoint, the read gets again the records the earlier read saw, up to its 12.
        reader = _reader(_cache_holding(_EARLIER_READ))
        history = _History([_record(11, item_id=1), _record(12, item_id=2), _record(13, item_id=3)])

        assert reader.read(history, now=_NOW).touched == frozenset({3})

    def test_a_record_of_no_series_names_nothing(self) -> None:
        reader = _reader(FakeCacheStore())

        assert reader.read(_History([_record(1, item_id=0)]), now=_NOW).touched == frozenset()


class TestTheCheckpoint:
    """Once staged, a read's checkpoint is the newest record it read, so the next read skips what this one saw.

    A read with nothing new leaves the checkpoint as it was, and so does one whose newest record has no date.
    """

    @pytest.mark.parametrize(
        "checkpoint",
        [
            pytest.param(None, id="first-read"),
            # It moves though this read has every title checked again, so the next read is in reach of it.
            pytest.param(_BEYOND_REACH, id="checkpoint-beyond-reach"),
        ],
    )
    def test_the_checkpoint_moves_to_the_newest_record_read(self, checkpoint: HistoryCheckpoint | None) -> None:
        # The newest record changes no file, and the next read still skips it.
        cache = _cache_holding(checkpoint)
        reader = _reader(cache)
        reader.read(_History([_record(5), _record(7, event="grabbed", date="2026-07-06T11:00:00Z")]), now=_NOW)

        reader.stage_checkpoint()

        assert cache.get_history_checkpoint(Arr.SONARR) == HistoryCheckpoint("2026-07-06T11:00:00Z", 7)

    @pytest.mark.parametrize(
        "records",
        [
            pytest.param([], id="no-record"),
            pytest.param([_record(11)], id="only-a-record-already-seen"),
            pytest.param(None, id="failed-read"),
        ],
    )
    def test_a_read_with_nothing_new_leaves_the_checkpoint_as_it_was(self, records: list[HistoryRecord] | None) -> None:
        cache = _cache_holding(_EARLIER_READ)
        reader = _reader(cache)
        reader.read(_History(records), now=_NOW)

        reader.stage_checkpoint()

        assert cache.get_history_checkpoint(Arr.SONARR) == _EARLIER_READ

    def test_a_newest_record_with_no_date_is_named_but_not_made_the_checkpoint(self) -> None:
        # A checkpoint with no date is one the reader can't read, which would have the next read check every title.
        cache = _cache_holding(_EARLIER_READ)
        reader = _reader(cache)

        scan = reader.read(_History([_record(13, item_id=5, date="")]), now=_NOW)
        reader.stage_checkpoint()

        assert scan.touched == frozenset({5})
        assert cache.get_history_checkpoint(Arr.SONARR) == _EARLIER_READ


class TestRead:
    """`ArrActivityReader.read` windows/dedups history queries off the stored checkpoint, clamping bad or future dates to a full rescan, and filters touched ids by event type."""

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
