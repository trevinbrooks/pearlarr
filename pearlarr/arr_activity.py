"""Arr-side activity detection between SeaDex checks.

The unchanged-title check keys only on SeaDex's `updated_at`, so a file the arr
changed under an *unchanged* SeaDex entry (quality upgrade, manual grab,
re-download after delete) would never be re-detected. Each run therefore fetches
the arr's `/api/v3/history/since` once, turns the file-state-changing history records
into touched item ids, and the run loop marks their AniList ids dirty, bypassing
the unchanged check for exactly those ids. An import of pearlarr's grab counts too: the arr
may import only part of it.

Pure history-read logic: no imports from the run machinery (the loop injects the fetch
callable), so the module stays cycle-free.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import final

from .arr_models import HistoryRecord
from .cache import AbstractCacheStore, HistoryCheckpoint
from .config import Arr

# Re-query overlap behind the checkpoint, and the hard lookback cap on a history query. The checkpoint is dated by
# pearlarr's clock and the arr answers by its own, so the overlap is how far ahead of the arr's pearlarr's clock may
# run before a read skips records. The cap is there because the reply is unpaged, so a long-idle checkpoint or an old
# pending import would pull months of events.
HISTORY_QUERY_OVERLAP_HOURS = 26
HISTORY_MAX_LOOKBACK_DAYS = 30

# File-state-changing events (casefolded). Deletes are checked against the
# upgrade reason (an upgrade-delete always pairs with an import event).
# Grabbed/renamed/failed/ignored change no file state and are excluded. Public so
# the Radarr reconcile matches import history off the same vocabulary.
IMPORT_EVENTS = frozenset({"downloadfolderimported", "seriesfolderimported", "moviefolderimported"})
_DELETE_EVENTS = frozenset({"episodefiledeleted", "moviefiledeleted"})

_HISTORY_DATE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


@dataclass(frozen=True, slots=True)
class ActivityRead:
    """One read's outcome: the touched item ids, or a re-check-everything signal."""

    touched: frozenset[int]
    rescan_all: bool
    """Set when history coverage is broken (a checkpoint older than the lookback
    window, or an unreadable stored date), so the id cursor may have skipped file
    changes. The caller must treat every title as dirty once (`touched` is empty
    then)."""


def parse_history_date(value: str) -> datetime | None:
    """Parse an ISO8601 stamp to an aware UTC datetime, or None."""

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def format_history_date(value: datetime) -> str:
    """Render an aware datetime as a UTC ISO8601 stamp, the form a history query and a stored checkpoint take."""

    return value.astimezone(UTC).strftime(_HISTORY_DATE_FORMAT)


@dataclass(frozen=True, slots=True)
class _QueryWindow:
    """The derived query cursor: where to fetch from, and whether coverage is broken."""

    query_date: datetime
    rescan_all: bool


@final
class ArrActivityReader:
    """One arr's per-run history read + checkpoint advance.

    `read` reads the stored checkpoint, queries the overlapped window, dedups
    on the id cursor and stashes the advanced checkpoint.
    `stage_checkpoint` stages it through the cache store. The run loop calls it
    only when the run covered the whole library, and it persists only at a
    non-dry-run save point (so a dry run never advances the cursor).
    """

    def __init__(self, arr: Arr, cache_store: AbstractCacheStore, logger: logging.Logger) -> None:
        self._arr = arr
        self._cache_store = cache_store
        self._logger = logger
        self._staged_checkpoint: HistoryCheckpoint | None = None

    def read(
        self,
        fetch: Callable[[str], list[HistoryRecord] | None],
        *,
        now: datetime | None = None,
    ) -> ActivityRead:
        """Read the window since the checkpoint for arr-side file changes.

        A fetch failure (None) fails open: nothing dirty, the checkpoint untouched
        so a coverage gap is re-detected next run. Any other read stashes a
        checkpoint of its own time and the newest record id seen. Broken coverage
        returns `rescan_all`, not a touched set.

        Args:
            fetch: The strategy's `history_since` (takes the ISO8601 query date).
            now: Time override (aware UTC). Defaults to `datetime.now(UTC)`.
        """

        now = now if now is not None else datetime.now(UTC)
        checkpoint = self._cache_store.get_history_checkpoint(self._arr)
        window = self._resolve_window(checkpoint, now)

        records = fetch(format_history_date(window.query_date))
        if records is None:
            # The fetch helper already warned (with the HTTP-level reason and the
            # same consequence), so this stays a debug line, not a second
            # stacked warning.
            self._logger.debug(
                f"Could not read {self._arr.capitalize()} history; skipping activity detection this run",
            )
            return ActivityRead(touched=frozenset(), rescan_all=False)

        last_id = checkpoint.last_id if checkpoint is not None else 0
        fresh = [record for record in records if record.id > last_id]
        newest_id = max((record.id for record in fresh), default=last_id)
        # Dated at this read, not by its newest record. Dated by the record, a month with no history would put the
        # checkpoint out of reach, and every later run would check every title again.
        self._staged_checkpoint = HistoryCheckpoint(since_date=format_history_date(now), last_id=newest_id)
        if window.rescan_all:
            return ActivityRead(touched=frozenset(), rescan_all=True)

        touched = frozenset(record.item_id for record in fresh if record.item_id > 0 and _is_file_change(record))
        return ActivityRead(touched=touched, rescan_all=False)

    def _resolve_window(self, checkpoint: HistoryCheckpoint | None, now: datetime) -> _QueryWindow:
        """Derive the history query cursor from the stored checkpoint."""

        floor = now - timedelta(days=HISTORY_MAX_LOOKBACK_DAYS)
        if checkpoint is None:
            # Bootstrap: no cursor at all, so cover the full lookback once.
            return _QueryWindow(floor, False)
        parsed = parse_history_date(checkpoint.since_date)
        if parsed is None:
            # Unreadable cursor date: coverage unknown, so replay the full
            # lookback and re-check everything once.
            return _QueryWindow(floor, True)
        # A checkpoint ahead of the clock, as after the clock is set back, counts as dated now, so the overlap
        # reaches back from this read.
        query_date = min(parsed, now) - timedelta(hours=HISTORY_QUERY_OVERLAP_HOURS)
        if query_date < floor:
            # The clamp truncates the window: events between the true
            # cursor and the floor are out of reach, so re-check everything.
            return _QueryWindow(floor, True)
        return _QueryWindow(query_date, False)

    def stage_checkpoint(self) -> None:
        """Stage the advanced checkpoint, if the read produced one."""

        if self._staged_checkpoint is None:
            return
        self._cache_store.put_history_checkpoint(self._arr, self._staged_checkpoint)


def _is_file_change(record: HistoryRecord) -> bool:
    """Whether a history record changed arr file state (import / real delete)."""

    event = record.event_type.casefold()
    if event in IMPORT_EVENTS:
        return True
    if event in _DELETE_EVENTS:
        return (record.reason or "").casefold() != "upgrade"
    return False
