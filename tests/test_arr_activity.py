# pyright: strict
"""The arr-side activity read (`ArrActivityReader`).

The reader asks the arr's history for the records since its checkpoint, from a little over a day before it, as the
two clocks may differ. With no checkpoint it asks from as far back as it reaches. A checkpoint from further back
than that, or one it can't read, has it ask from there too and have every title checked again, since the history it
skips may hide a change. It skips the records it has already seen and names the items a file change touched,
pearlarr's own grabs among them. It leaves a checkpoint of its own time and the newest record it has seen, so a quiet
arr's stays in reach. A failed read names nothing and leaves the checkpoint as it was.

What a run checks again by the read, and stores of it for the next run, is in `test_arr_run_recheck`.
"""

import logging
from datetime import UTC, datetime

import pytest

from pearlarr.arr_activity import ActivityRead, ArrActivityReader, parse_history_date
from pearlarr.arr_models import HistoryRecord
from pearlarr.cache import HistoryCheckpoint
from pearlarr.config import Arr

from .builders import FakeCacheStore, make_logger, pending_import
from .fakes import debug_logger

_NOW = datetime(2026, 7, 6, 12, 0, 0, tzinfo=UTC)
"""The time every read runs at."""

_FURTHEST_BACK = "2026-06-06T12:00:00Z"
"""Thirty days before `_NOW`, as far back as a read asks."""

_EARLIER_READ = HistoryCheckpoint("2026-07-06T10:00:00Z", 12)
"""The checkpoint a read two hours before `_NOW` left, the newest record it had seen 12."""

_BEYOND_REACH = HistoryCheckpoint("2026-05-27T12:00:00Z", 4)
"""A checkpoint forty days old, from further back than a read reaches."""

_OUR_GRAB = "3e5bd0c4a1f27e98b6d4c0a7f2e1b9d85c3a6f40"
"""The infohash of a torrent pearlarr grabbed."""


def _record(
    record_id: int,
    *,
    item_id: int = 1,
    event: str = "downloadFolderImported",
    download_id: str | None = None,
    reason: str | None = None,
) -> HistoryRecord:
    """Sonarr's history record `record_id`, by default of a file imported into series `item_id`.

    Each is dated two hours before `_NOW`. A read takes no account of a record's date.
    """

    return HistoryRecord(
        id=record_id,
        date="2026-07-06T10:00:00Z",
        item_id=item_id,
        event_type=event,
        download_id=download_id,
        reason=reason,
    )


class _History:
    """Sonarr's history as a read gets it: `records`, or None for a read that fails.

    `asked_from` holds each date a read asked for the history from.
    """

    def __init__(self, records: list[HistoryRecord] | None) -> None:
        self.records = records
        self.asked_from: list[str] = []

    def __call__(self, date: str) -> list[HistoryRecord] | None:
        self.asked_from.append(date)
        return self.records


def _cache_holding(checkpoint: HistoryCheckpoint | None) -> FakeCacheStore:
    """A cache holding `checkpoint` as Sonarr's, or no checkpoint for None."""

    cache = FakeCacheStore()
    if checkpoint is not None:
        cache.put_history_checkpoint(Arr.SONARR, checkpoint)
    return cache


def _reader(cache: FakeCacheStore, *, arr: Arr = Arr.SONARR) -> ArrActivityReader:
    """Sonarr's reader over `cache`, or `arr`'s."""

    return ArrActivityReader(arr, cache, make_logger())


@pytest.mark.parametrize(
    "date",
    [
        pytest.param("2026-07-06T12:00:00Z", id="utc"),
        pytest.param("2026-07-06T12:00:00", id="no-zone"),
        pytest.param("2026-07-06T14:00:00+02:00", id="offset"),
    ],
)
def test_a_history_date_reads_as_its_time_in_utc(date: str) -> None:
    # Sonarr writes its dates in UTC, ending in Z. One with no zone is taken as UTC.
    assert parse_history_date(date) == _NOW


class TestWhereAReadAsksFrom:
    """A read asks the history from a day and two hours before its checkpoint, or from as far back as it reaches.

    It asks from as far back as it reaches with no checkpoint, and with one from further back than that or one it
    can't read. Those two have every title checked again in place of naming items.
    """

    @pytest.mark.parametrize(
        ("checkpoint", "asked_from", "every_title_checked_again"),
        [
            pytest.param(_EARLIER_READ, "2026-07-05T08:00:00Z", False, id="recent-checkpoint"),
            pytest.param(None, _FURTHEST_BACK, False, id="no-checkpoint"),
            # The clock may have been set back since the read that left it.
            pytest.param(
                HistoryCheckpoint("2026-07-06T13:00:00Z", 12),
                "2026-07-05T10:00:00Z",
                False,
                id="checkpoint-ahead-of-the-clock",
            ),
            pytest.param(_BEYOND_REACH, _FURTHEST_BACK, True, id="checkpoint-beyond-reach"),
            # A date the reader can't read. No read stores one, so only an edited cache holds it.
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
        scan = _reader(_cache_holding(_BEYOND_REACH)).read(_History([_record(5)]), now=_NOW)

        assert scan == ActivityRead(touched=frozenset(), rescan_all=True)


class TestWhatAReadNames:
    """A read names the item of each record it hasn't seen that changed a file in it: an import, or a delete.

    A delete an upgrade made doesn't count, as the upgrade's import names the item. An import of pearlarr's own grab
    does, as the arr may import only part of a grab.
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

        assert reader.read(_History([_record(1, event=event)]), now=_NOW).touched == frozenset()

    def test_a_delete_an_upgrade_made_names_nothing_whatever_the_case(self) -> None:
        # Sonarr writes the reason as "Upgrade".
        reader = _reader(FakeCacheStore())
        history = _History(
            [
                _record(1, event="episodeFileDeleted", reason="Upgrade"),
                _record(2, event="episodeFileDeleted", reason="upgrade"),
            ],
        )

        assert reader.read(history, now=_NOW).touched == frozenset()

    def test_a_record_already_seen_is_skipped(self) -> None:
        # Asking from before its checkpoint, the read gets again the records the earlier read saw, up to its 12.
        reader = _reader(_cache_holding(_EARLIER_READ))
        history = _History([_record(11), _record(12), _record(13, item_id=3)])

        assert reader.read(history, now=_NOW).touched == frozenset({3})

    def test_a_record_of_no_series_names_nothing(self) -> None:
        # A record with no series id, or a null one, reads as item 0.
        reader = _reader(FakeCacheStore())

        assert reader.read(_History([_record(1, item_id=0)]), now=_NOW).touched == frozenset()


class TestTheCheckpoint:
    """Once staged, a read's checkpoint is the read's own time and the newest record it has seen.

    The next read skips what this one saw. The time is the read's and not the record's, so the checkpoint of an arr
    that writes nothing for a month stays in reach. A failed read leaves the checkpoint as it was.
    """

    @pytest.mark.parametrize(
        ("checkpoint", "records", "newest_seen"),
        [
            # The newest record changes no file, and the next read still skips it.
            pytest.param(None, [_record(5), _record(7, event="grabbed")], 7, id="first-read"),
            pytest.param(_EARLIER_READ, [], 12, id="no-record"),
            pytest.param(_EARLIER_READ, [_record(11)], 12, id="only-a-record-already-seen"),
            # With no record seen yet, the next read skips none.
            pytest.param(None, [], 0, id="first-read-of-an-empty-history"),
            # These reads have every title checked again. The next is in reach of the checkpoint, and doesn't.
            pytest.param(_BEYOND_REACH, [], 4, id="checkpoint-beyond-reach"),
            pytest.param(_BEYOND_REACH, [_record(5)], 5, id="checkpoint-beyond-reach-and-a-new-record"),
        ],
    )
    def test_a_read_leaves_a_checkpoint_of_its_own_time_and_the_newest_record_seen(
        self, checkpoint: HistoryCheckpoint | None, records: list[HistoryRecord], newest_seen: int
    ) -> None:
        cache = _cache_holding(checkpoint)
        reader = _reader(cache)
        reader.read(_History(records), now=_NOW)

        reader.stage_checkpoint()

        assert cache.get_history_checkpoint(Arr.SONARR) == HistoryCheckpoint("2026-07-06T12:00:00Z", newest_seen)

    def test_a_failed_read_leaves_the_checkpoint_as_it_was(self) -> None:
        cache = _cache_holding(_EARLIER_READ)
        reader = _reader(cache)
        reader.read(_History(None), now=_NOW)

        reader.stage_checkpoint()

        assert cache.get_history_checkpoint(Arr.SONARR) == _EARLIER_READ


class TestAFailedRead:
    """A failed read names nothing and leaves only a debug line, as the fetch has warned of the failure already.

    What checkpoint it leaves is in `TestTheCheckpoint`.
    """

    def test_a_failed_read_names_nothing_even_with_a_checkpoint_beyond_reach(self) -> None:
        # It doesn't have every title checked again either. The checkpoint, left as it was, has the next read do that.
        scan = _reader(_cache_holding(_BEYOND_REACH)).read(_History(None), now=_NOW)

        assert scan == ActivityRead(touched=frozenset(), rescan_all=False)

    def test_a_failed_read_leaves_only_a_debug_line(self, caplog: pytest.LogCaptureFixture) -> None:
        reader = ArrActivityReader(Arr.SONARR, FakeCacheStore(), debug_logger("pearlarr-activity-test"))

        reader.read(_History(None), now=_NOW)

        assert [record.levelno for record in caplog.records] == [logging.DEBUG]
