# pyright: strict
"""Tests for `RunReporter`: the events each call emits, and what it leaves on the run's state.

Each test compares the emitted events whole. How an event prints is the line builders' to test
(`test_output_scan_render`).
"""

import time
from dataclasses import replace

import pytest
from seadex import Tag

from pearlarr.arr_run_state import ArrRunState, ArrRunStats
from pearlarr.cache import CachedTitleUpdate
from pearlarr.config import Arr
from pearlarr.output import (
    Accent,
    ArrRunFinished,
    ArrRunSummary,
    ArrRunSummaryReady,
    ArrRunTally,
    CapReached,
    Event,
    GrabAction,
    GrabFailed,
    GrabStatus,
    GroupLabel,
    ItemStarted,
    NeedsActionCause,
    NeedsActionRow,
    ReleaseLabel,
    ReleaseSkipped,
    ScanFinished,
    ScanStarted,
    ScopeClosed,
    ScopeId,
    ScopeKind,
    ScopeOpened,
    Severity,
    SeverityCounter,
    StyledValue,
    TitleDetail,
    TitleHeader,
    TitleRow,
)
from pearlarr.output.events import TitleState
from pearlarr.releases import SkipReason
from pearlarr.reporter import RunReporter
from pearlarr.torrent_service import AddStatus, GrabResult
from pearlarr.wait_types import ImportWaitMode, PendingImportState

from .builders import (
    SEP,
    FakeCacheStore,
    ScriptedAniListClient,
    make_anilist_gateway,
    make_entry_record,
    make_release,
    pending_import,
    rg_group,
    title_claim,
)

_TITLE_1 = ScopeId(ScopeKind.TITLE, 1)
_TITLE_2 = ScopeId(ScopeKind.TITLE, 2)


def _reporter(
    store: FakeCacheStore | None = None,
    *,
    anilist_name: str | None = None,
    counts: SeverityCounter | None = None,
) -> tuple[RunReporter, list[Event]]:
    """A reporter over `store` (empty by default), and the events it emits.

    AniList names every title `anilist_name`, or none. `counts` is the run's severity counter.
    """

    events: list[Event] = []
    counter = counts if counts is not None else SeverityCounter()
    reporter = RunReporter(
        emit=events.append,
        counts=lambda: counter,
        cache_store=store if store is not None else FakeCacheStore(),
        anilist=make_anilist_gateway(ScriptedAniListClient(anilist_name)),
    )
    return reporter, events


def _checking_a_title(*, anilist_name: str | None = None) -> tuple[RunReporter, list[Event]]:
    """`_reporter(anilist_name=...)` with the title Frieren open as `_TITLE_1`, and the events emitted since."""

    reporter, events = _reporter(anilist_name=anilist_name)
    reporter.open_title_block(ArrRunState(arr=Arr.SONARR), "Frieren", make_entry_record())
    events.clear()
    return reporter, events


def _numbered(events: list[Event]) -> list[Event]:
    """`events` with title scopes numbered from 1 in the order they first appear, as `_TITLE_1` and `_TITLE_2`.

    Scope serials are minted process-wide, so a test's first title is serial 1 only in a fresh process.
    """

    numbers: dict[ScopeId, ScopeId] = {}

    def renumber(event: Event) -> Event:
        match event:
            case (
                ScopeOpened(scope=ScopeId() as scope)
                | ScopeClosed(scope=ScopeId() as scope)
                | TitleHeader(scope=ScopeId() as scope)
                | TitleDetail(scope=ScopeId() as scope)
                | TitleRow(scope=ScopeId() as scope)
                | ReleaseSkipped(scope=ScopeId() as scope)
                | GrabFailed(scope=ScopeId() as scope)
                | GrabAction(scope=ScopeId() as scope)
            ):
                return replace(event, scope=numbers.setdefault(scope, ScopeId(scope.kind, len(numbers) + 1)))
            case _:
                return event

    return [renumber(event) for event in events]


def _cached(update: CachedTitleUpdate) -> FakeCacheStore:
    """A store holding Sonarr's cached row for AniList title 1."""

    store = FakeCacheStore()
    store.update_cached_title(Arr.SONARR, 1, update)
    return store


class TestBoundaries:
    """The scan's start and end, an item's start, the cap line and the arr run's end, each one event.

    One title is open at a time: a boundary inside the scan closes the open title first, so a later warning never
    prints inside a title it isn't about.
    """

    def test_the_scan_start_says_the_arr_and_its_item_count(self) -> None:
        reporter, events = _reporter()

        reporter.log_arr_start(Arr.SONARR, 3)

        assert events == [ScanStarted(arr=Arr.SONARR, total=3)]

    def test_the_arr_run_end_says_its_arr(self) -> None:
        reporter, events = _reporter()

        reporter.arr_run_finished(Arr.SONARR)

        assert events == [ArrRunFinished(arr=Arr.SONARR)]

    def test_an_item_start_closes_the_open_title_first(self) -> None:
        reporter, events = _checking_a_title()

        reporter.log_arr_item_start(Arr.SONARR, "Frieren: Beyond Journey's End", 2, 3)

        assert _numbered(events) == [
            ScopeClosed(_TITLE_1),
            ItemStarted(arr=Arr.SONARR, index=2, total=3, title="Frieren: Beyond Journey's End"),
        ]

    def test_the_scan_end_closes_the_open_title_first(self) -> None:
        reporter, events = _checking_a_title()

        reporter.scan_finished(Arr.SONARR)

        assert _numbered(events) == [ScopeClosed(_TITLE_1), ScanFinished(arr=Arr.SONARR)]

    def test_the_cap_closes_the_open_title_first(self) -> None:
        reporter, events = _checking_a_title()

        reporter.log_max_torrents_added(5)

        assert _numbered(events) == [ScopeClosed(_TITLE_1), CapReached(cap=5)]


class TestTitleRows:
    """A title with no block of its own is one row, closing the open title first, and counts itself on the tally.

    A titled row repeats the AniList id only when the row shows a name.
    """

    def test_an_unmonitored_item_is_a_counted_row(self) -> None:
        reporter, events = _reporter()
        state = ArrRunState(arr=Arr.SONARR)

        reporter.log_arr_item_unmonitored(state, "Frieren")

        assert events == [TitleRow(TitleState.UNMONITORED, "Frieren")]
        assert state.stats == ArrRunStats(unmonitored=1)

    def test_an_item_with_no_mapping_is_a_counted_row(self) -> None:
        reporter, events = _reporter()
        state = ArrRunState(arr=Arr.SONARR)

        reporter.log_no_anilist_mappings(state, "Frieren")

        assert events == [TitleRow(TitleState.NO_MAPPING, "Frieren")]
        assert state.stats == ArrRunStats(no_mappings=1)

    def test_a_title_with_no_episodes_is_a_row(self) -> None:
        reporter, events = _reporter()

        reporter.log_no_episodes("Frieren")

        assert events == [TitleRow(TitleState.NO_EPISODES, "Frieren")]

    def test_a_title_with_no_seadex_entry_closes_the_last_title_and_is_a_counted_row(self) -> None:
        # The detail after the row stands alone: the row closed the title before it.
        reporter, events = _checking_a_title(anilist_name="Frieren 2nd Season")
        state = ArrRunState(arr=Arr.SONARR)

        reporter.log_no_sd_entry(state, 42)

        assert _numbered(events) == [
            ScopeClosed(_TITLE_1),
            TitleRow(TitleState.NO_ENTRY, "Frieren 2nd Season"),
            TitleDetail("anilist", StyledValue("42")),
        ]
        assert state.stats == ArrRunStats(no_seadex_entry=1)

    def test_a_title_seadex_could_not_answer_for_is_a_counted_row_under_its_stored_name(self) -> None:
        reporter, events = _reporter(_cached(CachedTitleUpdate(name="Frieren")))
        state = ArrRunState(arr=Arr.SONARR)

        reporter.log_seadex_unreachable(state, 1)

        assert events == [
            TitleRow(TitleState.NOT_CHECKED, "Frieren"),
            TitleDetail("anilist", StyledValue("1")),
            TitleDetail("status", StyledValue("SeaDex unreachable", Accent.DIM)),
        ]
        assert state.stats == ArrRunStats(seadex_unreachable=1)

    def test_an_ignored_title_is_named_by_its_arr_item_without_asking_anilist(self) -> None:
        reporter, events = _reporter(anilist_name="Sousou no Frieren")

        reporter.log_ignored_anilist_id(ArrRunState(arr=Arr.SONARR, arr_title="Frieren"), 42)

        assert events == [TitleRow(TitleState.IGNORED, "Frieren"), TitleDetail("anilist", StyledValue("42"))]

    def test_a_titled_row_nothing_names_shows_the_id_once(self) -> None:
        reporter, events = _reporter()

        reporter.log_no_sd_entry(ArrRunState(arr=Arr.SONARR), 42)

        assert events == [TitleRow(TitleState.NO_ENTRY, "AniList #42")]


class TestTitleNames:
    """A title is named by its stored name, else AniList's, else the arr item's own, else its id."""

    @pytest.mark.parametrize(
        ("cached", "anilist_name", "arr_title", "named"),
        [
            pytest.param(
                CachedTitleUpdate(name="Frieren", url="https://releases.moe/1"),
                "Sousou no Frieren",
                "Frieren: Beyond Journey's End",
                "Frieren",
                id="stored",
            ),
            # A row written while AniList was unreachable has no name.
            pytest.param(
                CachedTitleUpdate(url="https://releases.moe/1"),
                "Sousou no Frieren",
                "Frieren: Beyond Journey's End",
                "Sousou no Frieren",
                id="anilist",
            ),
            pytest.param(
                CachedTitleUpdate(url="https://releases.moe/1"),
                None,
                "Frieren: Beyond Journey's End",
                "Frieren: Beyond Journey's End",
                id="arr-item",
            ),
            pytest.param(CachedTitleUpdate(url="https://releases.moe/1"), None, "", "AniList #1", id="id"),
        ],
    )
    def test_an_unchanged_title_takes_the_first_name_it_has(
        self, cached: CachedTitleUpdate, anilist_name: str | None, arr_title: str, named: str
    ) -> None:
        reporter, events = _reporter(_cached(cached), anilist_name=anilist_name)

        reporter.log_cached_title(ArrRunState(arr=Arr.SONARR, arr_title=arr_title), 1)

        assert [event.title for event in events if isinstance(event, TitleHeader)] == [named]


class TestTitleBlocks:
    """Each title's block opens with its header.

    A checked title's block stays open for what follows. An unchanged title's block and a pending import's are whole
    on their own and close themselves.
    """

    def test_a_checked_title_opens_its_block_and_is_left_on_the_runs_state(self) -> None:
        reporter, events = _reporter()
        state = ArrRunState(arr=Arr.SONARR)
        entry = make_entry_record(anilist_id=154587, url="https://releases.moe/154587", is_incomplete=True)

        reporter.open_title_block(state, "Frieren", entry, coverage="S01 E01-E28")

        assert _numbered(events) == [
            ScopeOpened(_TITLE_1, label="Frieren"),
            TitleHeader(
                TitleState.CHECKING,
                "Frieren",
                anilist_id=154587,
                coverage="S01 E01-E28",
                url="https://releases.moe/154587",
                incomplete=True,
                scope=_TITLE_1,
            ),
        ]
        # Left for the grab and the summary to read.
        per_title = state.per_title
        assert (per_title.title_name, per_title.entry_url, per_title.entry_coverage) == (
            "Frieren",
            "https://releases.moe/154587",
            "S01 E01-E28",
        )

    def test_a_new_title_closes_the_last(self) -> None:
        reporter, events = _checking_a_title()

        reporter.open_title_block(ArrRunState(arr=Arr.SONARR), "Frieren 2nd Season", make_entry_record(anilist_id=2))

        assert _numbered(events) == [
            ScopeClosed(_TITLE_1),
            ScopeOpened(_TITLE_2, label="Frieren 2nd Season"),
            TitleHeader(
                TitleState.CHECKING, "Frieren 2nd Season", anilist_id=2, url="https://releases.moe/1", scope=_TITLE_2
            ),
        ]

    def test_an_unchanged_title_is_a_whole_counted_block_from_its_cached_row(self) -> None:
        store = _cached(CachedTitleUpdate(name="Frieren", coverage="S01 E01-E28", url="https://releases.moe/1"))
        reporter, events = _reporter(store)
        state = ArrRunState(arr=Arr.SONARR)

        reporter.log_cached_title(state, 1)

        assert _numbered(events) == [
            ScopeOpened(_TITLE_1, label="Frieren"),
            TitleHeader(
                TitleState.UNCHANGED,
                "Frieren",
                anilist_id=1,
                coverage="S01 E01-E28",
                url="https://releases.moe/1",
                scope=_TITLE_1,
            ),
            ScopeClosed(_TITLE_1),
        ]
        assert state.stats == ArrRunStats(unchanged=1)

    def test_a_pending_import_is_a_whole_block_from_its_claim_on_the_series_reported(self) -> None:
        pending = pending_import(
            claims=(
                title_claim(
                    anilist_id=1, series_id=7, title="Show", window_coverage="S01 E01-E13", url="https://releases.moe/1"
                ),
                title_claim(
                    anilist_id=2, series_id=8, title="Other", window_coverage="S02 E01", url="https://releases.moe/2"
                ),
            ),
        )
        reporter, events = _reporter()

        reporter.log_pending_import(PendingImportState.DOWNLOADED, pending, 8)

        label = f"Show & Other{SEP}SubGroup"
        assert _numbered(events) == [
            ScopeOpened(_TITLE_1, label=label),
            TitleHeader(TitleState.DOWNLOADED, label, coverage="S02 E01", url="https://releases.moe/2", scope=_TITLE_1),
            ScopeClosed(_TITLE_1),
        ]

    @pytest.mark.parametrize(
        ("state", "shown"),
        [
            (PendingImportState.DOWNLOADING, TitleState.DOWNLOADING),
            (PendingImportState.DOWNLOADED, TitleState.DOWNLOADED),
            (PendingImportState.IMPORTED, TitleState.IMPORTED),
        ],
    )
    def test_a_pending_import_reads_as_its_state(self, state: PendingImportState, shown: TitleState) -> None:
        reporter, events = _reporter()
        pending = pending_import()

        reporter.log_pending_import(state, pending, 7)

        assert [event.state for event in events if isinstance(event, TitleHeader)] == [shown]

    @pytest.mark.parametrize("state", [PendingImportState.GONE, PendingImportState.ERRORED])
    def test_a_gone_or_errored_pending_import_says_nothing(self, state: PendingImportState) -> None:
        # The wait pass says what happened to it.
        reporter, events = _reporter()
        pending = pending_import()

        reporter.log_pending_import(state, pending, 7)

        assert events == []


class TestTitleFacts:
    """A detail, a skipped release and a failed grab post inside the open title and leave it open."""

    def test_facts_post_inside_the_open_title(self) -> None:
        reporter, events = _checking_a_title()
        notice = StyledValue("GroupA private-only (private releases not supported)", Accent.CAUTION)
        skipped = ReleaseSkipped(
            group="GroupA", tracker="AB", reason=SkipReason.PRIVATE_ONLY, url="https://animebytes.tv/torrents.php?id=1"
        )
        failed = GrabFailed(group="GroupB", url="https://nyaa.si/view/2", error="tracker down")

        reporter.detail("skipped", notice, severity=Severity.WARNING)
        reporter.post(skipped)
        reporter.post(failed)

        assert _numbered(events) == [
            TitleDetail("skipped", notice, severity=Severity.WARNING, scope=_TITLE_1),
            replace(skipped, scope=_TITLE_1),
            replace(failed, scope=_TITLE_1),
        ]

    def test_a_title_with_no_suitable_releases_says_so_and_counts_itself(self) -> None:
        reporter, events = _checking_a_title()
        state = ArrRunState(arr=Arr.SONARR)

        reporter.log_no_seadex_releases(state)

        assert _numbered(events) == [
            TitleDetail("status", StyledValue("no suitable releases on SeaDex", Accent.DIM), scope=_TITLE_1)
        ]
        assert state.stats == ArrRunStats(no_releases=1)


_IN_QBIT = GrabResult(outcome=AddStatus.ALREADY_IN_QBIT, name="[GroupA] Frieren S01 1080p.mkv", group="GroupA")
_ADDED = GrabResult(outcome=AddStatus.ADDED, name="[GroupA] Frieren S01 Specials 1080p.mkv", group="GroupA")


def _action_block(results: list[GrabResult], *, dry_run: bool = False, waiting_to_import: bool = False) -> GrabAction:
    """The action block posted in the open title after the grabs gave `results` for SeaDex's one group, GroupA."""

    reporter, events = _checking_a_title()
    listing = {"GroupA": rg_group({"https://nyaa.si/view/1": make_release(download=True)})}

    reporter.log_seadex_action(listing, results, dry_run=dry_run, waiting_to_import=waiting_to_import)

    (action,) = _numbered(events)
    assert isinstance(action, GrabAction)
    assert action.scope == _TITLE_1
    return action


class TestActionBlock:
    """The action block, posted in the open title after the title's grabs.

    It says grabbing, would grab (dry run) or already in qBittorrent, names only the groups it grabs from, and lists
    the added before the already there.
    """

    @pytest.mark.parametrize(
        ("results", "dry_run", "status"),
        [
            pytest.param([_ADDED], False, GrabStatus.GRABBING, id="added"),
            pytest.param([_ADDED], True, GrabStatus.WOULD_GRAB, id="added-in-a-dry-run"),
            pytest.param([_IN_QBIT], False, GrabStatus.ALREADY_IN_QBIT, id="already-there"),
            pytest.param([_IN_QBIT], True, GrabStatus.ALREADY_IN_QBIT, id="already-there-in-a-dry-run"),
            pytest.param([_IN_QBIT, _ADDED], False, GrabStatus.GRABBING, id="one-of-each"),
        ],
    )
    def test_the_status_says_whether_anything_is_added(
        self, results: list[GrabResult], dry_run: bool, status: GrabStatus
    ) -> None:
        assert _action_block(results, dry_run=dry_run).status == status

    def test_the_added_are_listed_before_the_already_there(self) -> None:
        assert _action_block([_IN_QBIT, _ADDED]) == GrabAction(
            status=GrabStatus.GRABBING,
            groups=(GroupLabel("GroupA"),),
            grabbed=(ReleaseLabel("[GroupA] Frieren S01 Specials 1080p.mkv", "GroupA"),),
            in_qbit=(ReleaseLabel("[GroupA] Frieren S01 1080p.mkv", "GroupA"),),
            scope=_TITLE_1,
        )

    def test_the_block_says_when_it_waits_to_import(self) -> None:
        assert _action_block([_IN_QBIT], waiting_to_import=True).waiting_to_import is True

    def test_the_groups_are_only_those_grabbed_from_with_their_tags_in_order(self) -> None:
        reporter, events = _reporter()
        listing = {
            "GroupA": rg_group(
                {"https://nyaa.si/view/1": make_release(download=True)},
                tags=frozenset({Tag.VFR, Tag.HDR, Tag.DOLBY_VISION, Tag.DEBAND_REQUIRED, Tag.BROKEN}),
            ),
            # Listed on SeaDex, but nothing of it is grabbed.
            "GroupB": rg_group({"https://nyaa.si/view/2": make_release(url="https://nyaa.si/view/2")}),
        }

        reporter.log_seadex_action(listing, [_ADDED], dry_run=False, waiting_to_import=False)

        assert [event.groups for event in events if isinstance(event, GrabAction)] == [
            (GroupLabel("GroupA", tags=("Broken", "Deband Required", "Dolby Vision", "HDR", "VFR")),),
        ]

    def test_no_results_say_nothing(self) -> None:
        # The skipped, failed and held-by-cap rows say why.
        reporter, events = _checking_a_title()
        listing = {"GroupA": rg_group({"https://nyaa.si/view/1": make_release(download=True)})}

        reporter.log_seadex_action(listing, [], dry_run=True, waiting_to_import=False)

        assert events == []


def _title_needing_action(cause: NeedsActionCause) -> NeedsActionRow:
    return NeedsActionRow(
        title="Frieren",
        coverage="S01 E01-E28",
        group="GroupA",
        url="https://releases.moe/154587",
        reason="needs a hand",
        cause=cause,
    )


def _summary(state: ArrRunState, *, dry_run: bool = False, has_client: bool = True) -> ArrRunSummary:
    """The one summary a reporter emits for `state`."""

    reporter, events = _reporter()
    reporter.log_arr_run_summary(state, dry_run=dry_run, has_client=has_client)
    (ready,) = events
    assert isinstance(ready, ArrRunSummaryReady)
    return ready.summary


class TestSummary:
    """The arr run summary, read from the run's state.

    It carries the tally, the grabbed count, the wait, the issues since the run's mark, the elapsed time, and one tip
    by precedence. A dry run's note says whether qBittorrent is set up.
    """

    def test_the_summary_reads_the_runs_state(self, monkeypatch: pytest.MonkeyPatch) -> None:
        counts = SeverityCounter()
        counts.record(Severity.ERROR)  # before this arr run started
        reporter, events = _reporter(counts=counts)
        stats = ArrRunStats(
            checked=3, up_to_date=1, needs_action=[_title_needing_action(NeedsActionCause.PRIVATE_ONLY)]
        )
        state = ArrRunState(
            arr=Arr.SONARR,
            import_wait_mode=ImportWaitMode.BLOCKING,
            stats=stats,
            torrents_added=2,
            started_monotonic=38.0,
            counts_mark=reporter.counts_mark(),
        )
        counts.record(Severity.WARNING)
        counts.record(Severity.WARNING)
        counts.record(Severity.ERROR)
        # The reporter reads the clock itself, with no seam to hand it one.
        monkeypatch.setattr(time, "monotonic", lambda: 100.0)

        reporter.log_arr_run_summary(state, dry_run=False, has_client=True)

        assert events == [
            ArrRunSummaryReady(
                summary=ArrRunSummary(
                    arr=Arr.SONARR,
                    dry_run_note=None,
                    grabbed_count=2,
                    tally=ArrRunTally.from_stats(stats),
                    wait_mode_on=True,
                    warnings=2,
                    errors=1,
                    elapsed_s=62.0,
                    tip=NeedsActionCause.PRIVATE_ONLY,
                ),
            ),
        ]

    @pytest.mark.parametrize(
        ("has_client", "note"),
        [(True, "nothing grabbed"), (False, "qBittorrent not configured; nothing grabbed")],
    )
    def test_a_dry_runs_note_says_whether_qbittorrent_is_set_up(self, has_client: bool, note: str) -> None:
        summary = _summary(ArrRunState(arr=Arr.SONARR), dry_run=True, has_client=has_client)

        assert summary.dry_run_note == note

    @pytest.mark.parametrize(("mode", "on"), [(ImportWaitMode.OFF, False), (ImportWaitMode.DEFERRED, True)])
    def test_the_wait_is_on_unless_its_mode_is_off(self, mode: ImportWaitMode, on: bool) -> None:
        assert _summary(ArrRunState(arr=Arr.SONARR, import_wait_mode=mode)).wait_mode_on is on

    @pytest.mark.parametrize(
        ("causes", "tip"),
        [
            pytest.param(
                [NeedsActionCause.PRIVATE_ONLY_NO_FALLBACK],
                NeedsActionCause.PRIVATE_ONLY_NO_FALLBACK,
                id="no-fallback",
            ),
            pytest.param(
                [NeedsActionCause.PRIVATE_ONLY_OUTDATED],
                NeedsActionCause.PRIVATE_ONLY_OUTDATED,
                id="outdated",
            ),
            pytest.param(
                [NeedsActionCause.PRIVATE_ONLY_OUTDATED, NeedsActionCause.PRIVATE_ONLY_NO_FALLBACK],
                NeedsActionCause.PRIVATE_ONLY_NO_FALLBACK,
                id="no-fallback-before-outdated",
            ),
            pytest.param(
                [NeedsActionCause.UNSUPPORTED_TRACKER, NeedsActionCause.PRIVATE_ONLY],
                NeedsActionCause.PRIVATE_ONLY,
                id="private-only-past-a-cause-with-no-tip",
            ),
            pytest.param([NeedsActionCause.UNSUPPORTED_TRACKER], None, id="no-tip"),
        ],
    )
    def test_the_tip_is_the_first_by_precedence_of_the_causes_needing_action(
        self, causes: list[NeedsActionCause], tip: NeedsActionCause | None
    ) -> None:
        stats = ArrRunStats(needs_action=[_title_needing_action(cause) for cause in causes])

        assert _summary(ArrRunState(arr=Arr.SONARR, stats=stats)).tip is tip
