# pyright: strict
"""Tests for the scan rendering layer.

Two halves over ONE set of goldens (the data in `scan_goldens`, captured
from the live reporter): the pure `scan_lines` builders reproduce the exact
`(level, message, payload)` tuples per event, and the RichRenderer's scan branch
renders the same lines through the shared payload renderers on the shared
Console at LOGGER-parity gating. Plus the generalized TITLE-indent position
rule for diagnostics.
"""

import logging
from dataclasses import replace

import pytest

from pearlarr.config import Arr
from pearlarr.log import LOG_NAME
from pearlarr.output import (
    Accent,
    ArrRunSummaryReady,
    Diagnostic,
    GrabAction,
    GrabFailed,
    GrabStatus,
    GroupLabel,
    ItemStarted,
    ReleaseSkipped,
    RichRenderer,
    ScanFinished,
    ScanStarted,
    ScopeClosed,
    ScopeId,
    ScopeKind,
    ScopeOpened,
    Severity,
    StyledValue,
    TitleDetail,
    TitleHeader,
    TitleRow,
)
from pearlarr.output.console_lines import ConsoleLine
from pearlarr.output.console_text import KeyValue, SeparatorRule, StyledLine, TitledRule
from pearlarr.output.events import TitleState
from pearlarr.output.scan_lines import (
    accent_style,
    arr_run_summary_lines,
    cap_reached_lines,
    grab_action_lines,
    grab_failed_lines,
    item_started_lines,
    release_skipped_lines,
    scan_started_lines,
    title_detail_lines,
    title_header_lines,
    title_row_lines,
)
from pearlarr.releases import NO_ANOTHER_TITLES_COUNTS, AnotherTitlesCounts, SkipReason

from .fakes import feed_renderer, plain_lines, rich_renderer
from .scan_goldens import (
    ACTION_DOWNLOADING_NO_WAIT,
    ACTION_DOWNLOADING_NO_WAIT_LINES,
    ACTION_DOWNLOADING_WAITING,
    ACTION_DOWNLOADING_WAITING_LINES,
    ACTION_DRY,
    ACTION_DRY_LINES,
    ACTION_FRESH,
    ACTION_FRESH_LINES,
    ACTION_MIXED,
    ACTION_MIXED_LINES,
    CACHED_BARE,
    CACHED_BARE_LINES,
    CACHED_FULL,
    CACHED_FULL_LINES,
    CAP_REACHED,
    CAP_REACHED_LINES,
    CHECKING_FULL,
    CHECKING_FULL_LINES,
    CHECKING_URL_ONLY,
    CHECKING_URL_ONLY_LINES,
    IGNORED_LINES,
    IGNORED_ROW,
    ITEM_STARTED_RADARR,
    ITEM_STARTED_RADARR_LINES,
    ITEM_STARTED_SONARR,
    ITEM_STARTED_SONARR_LINES,
    NO_ENTRY_RESOLVED_DETAIL,
    NO_ENTRY_RESOLVED_LINES,
    NO_ENTRY_RESOLVED_ROW,
    NO_ENTRY_UNRESOLVED_LINES,
    NO_ENTRY_UNRESOLVED_ROW,
    NO_EPISODES_LINES,
    NO_EPISODES_ROW,
    NO_MAPPING_LINES,
    NO_MAPPING_ROW,
    NO_RELEASES_DETAIL,
    NO_RELEASES_LINES,
    PENDING_DOWNLOADED_LINES,
    PENDING_IMPORT_DOWNLOADED,
    PENDING_IMPORT_IMPORTED,
    PENDING_IMPORT_QUEUED,
    PENDING_IMPORTED_LINES,
    PENDING_QUEUED_LINES,
    SCAN_STARTED_RADARR,
    SCAN_STARTED_RADARR_LINES,
    SCAN_STARTED_SONARR,
    SCAN_STARTED_SONARR_LINES,
    SUMMARY_DRY_HAS_CLIENT,
    SUMMARY_DRY_HAS_CLIENT_LINES,
    SUMMARY_DRY_NO_CLIENT,
    SUMMARY_DRY_NO_CLIENT_LINES,
    SUMMARY_MINIMAL,
    SUMMARY_MINIMAL_LINES,
    SUMMARY_RICH,
    SUMMARY_RICH_LINES,
    SUMMARY_WAIT_OFF,
    SUMMARY_WAIT_OFF_LINES,
    UNMONITORED_LINES,
    UNMONITORED_ROW,
    UNREACHABLE_ANILIST_DETAIL,
    UNREACHABLE_LINES,
    UNREACHABLE_ROW,
    UNREACHABLE_STATUS_DETAIL,
    Line,
    srow,
)


def _as_lines(lines: tuple[ConsoleLine, ...]) -> tuple[Line, ...]:
    return tuple((line.level, line.message, line.payload) for line in lines)


def _skip(reason: SkipReason, counts: AnotherTitlesCounts = NO_ANOTHER_TITLES_COUNTS) -> ReleaseSkipped:
    """GroupA's release at https://x/1 on Nyaa, skipped for `reason`."""

    return ReleaseSkipped(group="GroupA", tracker="Nyaa", reason=reason, url="https://x/1", counts=counts)


# --- the pure builders vs. the reporter goldens ---------------------------------------


class TestBuilders:
    """The pure line builders match their golden Line tuples for every scan, title, action, and summary event."""

    def test_scan_started(self) -> None:
        assert _as_lines(scan_started_lines(SCAN_STARTED_SONARR)) == SCAN_STARTED_SONARR_LINES
        assert _as_lines(scan_started_lines(SCAN_STARTED_RADARR)) == SCAN_STARTED_RADARR_LINES

    def test_item_started(self) -> None:
        assert _as_lines(item_started_lines(ITEM_STARTED_SONARR)) == ITEM_STARTED_SONARR_LINES
        assert _as_lines(item_started_lines(ITEM_STARTED_RADARR)) == ITEM_STARTED_RADARR_LINES

    def test_title_rows(self) -> None:
        for event, expected in (
            (UNMONITORED_ROW, UNMONITORED_LINES),
            (NO_MAPPING_ROW, NO_MAPPING_LINES),
            (NO_EPISODES_ROW, NO_EPISODES_LINES),
            (IGNORED_ROW, IGNORED_LINES),
            (NO_ENTRY_UNRESOLVED_ROW, NO_ENTRY_UNRESOLVED_LINES),
        ):
            assert _as_lines(title_row_lines(event)) == expected

    def test_title_row_accents(self) -> None:
        plain = TitleRow(state=TitleState.CHECKING, label="Focal", accent=Accent.PLAIN)
        assert title_row_lines(plain)[1].payload == StyledLine(style="")
        good = TitleRow(state=TitleState.IMPORTED, label="Done", accent=Accent.GOOD)
        assert title_row_lines(good)[1].payload == StyledLine(style="green")

    def test_title_headers(self) -> None:
        for event, expected in (
            (CHECKING_FULL, CHECKING_FULL_LINES),
            (CHECKING_URL_ONLY, CHECKING_URL_ONLY_LINES),
            (CACHED_FULL, CACHED_FULL_LINES),
            (CACHED_BARE, CACHED_BARE_LINES),
            (PENDING_IMPORT_QUEUED, PENDING_QUEUED_LINES),
            (PENDING_IMPORT_DOWNLOADED, PENDING_DOWNLOADED_LINES),
            (PENDING_IMPORT_IMPORTED, PENDING_IMPORTED_LINES),
        ):
            assert _as_lines(title_header_lines(event)) == expected

    def test_incomplete_tail_goes_on_the_files_row_when_url_absent(self) -> None:
        event = TitleHeader(state=TitleState.CHECKING, title="Frieren", coverage="S01 E01-E28", incomplete=True)
        last = title_header_lines(event)[-1]
        assert last.message == "    files     S01 E01-E28"
        assert isinstance(last.payload, KeyValue)
        assert last.payload.tail == "(marked incomplete on SeaDex)"

    def test_title_details(self) -> None:
        composed = (
            _as_lines(title_row_lines(UNREACHABLE_ROW))
            + _as_lines(title_detail_lines(UNREACHABLE_ANILIST_DETAIL))
            + _as_lines(title_detail_lines(UNREACHABLE_STATUS_DETAIL))
        )
        assert composed == UNREACHABLE_LINES
        resolved = _as_lines(title_row_lines(NO_ENTRY_RESOLVED_ROW)) + _as_lines(
            title_detail_lines(NO_ENTRY_RESOLVED_DETAIL),
        )
        assert resolved == NO_ENTRY_RESOLVED_LINES
        assert _as_lines(title_detail_lines(NO_RELEASES_DETAIL)) == NO_RELEASES_LINES

    def test_title_detail_carries_its_severity_and_tail(self) -> None:
        event = TitleDetail(
            label="status",
            value=StyledValue("size mismatch", Accent.CAUTION),
            severity=Severity.WARNING,
            tail="(re-checked next run)",
        )
        (line,) = title_detail_lines(event)
        assert line.level == logging.WARNING
        assert line.message == "    status    size mismatch"
        assert line.payload == KeyValue(
            key="status",
            value="size mismatch",
            key_width=9,
            value_style="yellow",
            indent=2,
            sep="",
            tail="(re-checked next run)",
        )

    @pytest.mark.parametrize(
        ("event", "level", "message"),
        [
            pytest.param(
                _skip(SkipReason.PRIVATE_ONLY),
                logging.WARNING,
                "    skipped   GroupA on Nyaa (private-only)",
                id="private-only",
            ),
            pytest.param(
                _skip(SkipReason.TRACKER_NOT_SELECTED),
                logging.INFO,
                "    skipped   https://x/1 (tracker Nyaa not in your selected list)",
                id="tracker-not-selected",
            ),
            pytest.param(
                _skip(SkipReason.UNSUPPORTED_TRACKER),
                logging.WARNING,
                "    skipped   https://x/1 (tracker Nyaa not yet supported)",
                id="unsupported-tracker",
            ),
            pytest.param(
                _skip(SkipReason.MISNUMBERED),
                logging.WARNING,
                "    skipped   https://x/1 (numbering does not match its SeaDex listing)",
                id="misnumbered",
            ),
            pytest.param(
                _skip(SkipReason.EPISODE_TITLES_CONTRADICT),
                logging.WARNING,
                "    skipped   https://x/1 (episode titles contradict its numbers)",
                id="episode-titles-contradict",
            ),
            pytest.param(
                _skip(SkipReason.PLACED_ELSEWHERE, AnotherTitlesCounts(another_titles=12, unplaced=6)),
                logging.WARNING,
                "    skipped   https://x/1 (12 files are another title's, 6 could not be placed)",
                id="placed-elsewhere-some-unplaced",
            ),
            pytest.param(
                _skip(SkipReason.PLACED_ELSEWHERE, AnotherTitlesCounts(another_titles=1, unplaced=0)),
                logging.WARNING,
                "    skipped   https://x/1 (1 file is another title's)",
                id="placed-elsewhere-one-file",
            ),
            pytest.param(
                _skip(SkipReason.AIRED_ONLY),
                logging.INFO,
                "    skipped   https://x/1 (its episodes are not in Sonarr's order of the series)",
                id="aired-only",
            ),
            pytest.param(
                _skip(SkipReason.PLACEMENT_INPUT_UNREAD),
                logging.WARNING,
                "    skipped   https://x/1 (a read the placement needs failed)",
                id="placement-input-unread",
            ),
        ],
    )
    def test_a_skipped_release_says_why(self, event: ReleaseSkipped, level: int, message: str) -> None:
        assert [(line.level, line.message) for line in release_skipped_lines(event)] == [(level, message)]

    def test_a_skipped_release_is_a_yellow_detail_row(self) -> None:
        (line,) = release_skipped_lines(_skip(SkipReason.PRIVATE_ONLY))
        assert line.payload == KeyValue(
            key="skipped", value="GroupA on Nyaa (private-only)", key_width=9, value_style="yellow", indent=2, sep=""
        )

    def test_a_failed_grab_is_a_yellow_warning_that_retries_next_run(self) -> None:
        event = GrabFailed(group="GroupA", url="https://x/1", error="tracker down")
        value = "could not grab https://x/1: tracker down; will retry next run"

        assert _as_lines(grab_failed_lines(event)) == (
            (
                logging.WARNING,
                f"    failed    {value}",
                KeyValue(key="failed", value=value, key_width=9, value_style="yellow", indent=2, sep=""),
            ),
        )

    def test_grab_actions(self) -> None:
        for event, expected in (
            (ACTION_FRESH, ACTION_FRESH_LINES),
            (ACTION_MIXED, ACTION_MIXED_LINES),
            (ACTION_DRY, ACTION_DRY_LINES),
            (ACTION_DOWNLOADING_WAITING, ACTION_DOWNLOADING_WAITING_LINES),
            (ACTION_DOWNLOADING_NO_WAIT, ACTION_DOWNLOADING_NO_WAIT_LINES),
        ):
            assert _as_lines(grab_action_lines(event)) == expected

    def test_multi_tag_group_renders_in_event_order(self) -> None:
        # The event carries an ORDERED tag tuple, fixing today's frozenset-random
        # join order. The rendered form is pinned here.
        event = GrabAction(
            status=GrabStatus.GRABBING,
            groups=(GroupLabel(name="GroupA", tags=("HDR", "Dual Audio")),),
            grabbed=(),
            in_qbit=(),
        )
        assert grab_action_lines(event)[1].message == "    group     GroupA [HDR, Dual Audio]"

    def test_cap_reached(self) -> None:
        assert _as_lines(cap_reached_lines(CAP_REACHED)) == CAP_REACHED_LINES

    def test_run_summaries(self) -> None:
        for event, expected in (
            (SUMMARY_RICH, SUMMARY_RICH_LINES),
            (SUMMARY_DRY_HAS_CLIENT, SUMMARY_DRY_HAS_CLIENT_LINES),
            (SUMMARY_DRY_NO_CLIENT, SUMMARY_DRY_NO_CLIENT_LINES),
            (SUMMARY_MINIMAL, SUMMARY_MINIMAL_LINES),
            (SUMMARY_WAIT_OFF, SUMMARY_WAIT_OFF_LINES),
        ):
            assert _as_lines(arr_run_summary_lines(event)) == expected

    def test_a_wait_counter_at_zero_shows_no_row_with_the_wait_on(self) -> None:
        event = ArrRunSummaryReady(summary=replace(SUMMARY_MINIMAL.summary, wait_mode_on=True))
        assert _as_lines(arr_run_summary_lines(event)) == SUMMARY_MINIMAL_LINES

    def test_warnings_without_errors_color_the_issues_row_yellow(self) -> None:
        event = ArrRunSummaryReady(summary=replace(SUMMARY_MINIMAL.summary, warnings=2))
        # The issues row is the last before the closing rule.
        issues = _as_lines(arr_run_summary_lines(event))[-2]
        assert issues == srow("  issues       : 2 warnings, 0 errors", "issues", "2 warnings, 0 errors", style="yellow")

    def test_accent_style_covers_every_accent(self) -> None:
        assert {accent: accent_style(accent) for accent in Accent} == {
            Accent.PLAIN: "",
            Accent.DIM: "grey50",
            Accent.GOOD: "green",
            Accent.CAUTION: "yellow",
            Accent.BAD: "red",
            Accent.ACCENT: "cyan",
            Accent.FOCUS: "bold",
            Accent.NOTE: "blue",
        }


# --- the RichRenderer scan console branch ------------------------------------------------

_WIDTH = 100


def _expected_console(*line_groups: tuple[Line, ...], width: int = _WIDTH) -> list[str]:
    """The console text the golden lines should render as, derived independently of the renderer.

    Rules span the width, kv tails append, and titles use the payload's
    (possibly console-only-annotated) title.
    """

    out: list[str] = []
    for lines in line_groups:
        for _level, message, payload in lines:
            match payload:
                case TitledRule(title=title, heavy=heavy):
                    out.append(("━" if heavy else "─") * width)
                    out.append(title)
                case SeparatorRule(char=char):
                    out.append(("━" if "=" in char else "─") * width)
                case KeyValue(tail=tail):
                    out.append(f"{message} {tail}" if tail else message)
                case StyledLine() | None:
                    out.append(message)
    return out


class TestRichRendererScanBranch:
    """The RichRenderer scan branch matches the golden lines, honors level gating, and no-ops without a console."""

    def test_renders_a_scan_sequence_in_order(self) -> None:
        renderer, stream = rich_renderer(width=_WIDTH)
        feed_renderer(renderer, SCAN_STARTED_SONARR, ITEM_STARTED_SONARR, CHECKING_FULL, ACTION_FRESH, CAP_REACHED)
        assert plain_lines(stream) == _expected_console(
            SCAN_STARTED_SONARR_LINES,
            ITEM_STARTED_SONARR_LINES,
            CHECKING_FULL_LINES,
            ACTION_FRESH_LINES,
            CAP_REACHED_LINES,
        )

    def test_renders_the_summary_with_the_console_only_dry_note(self) -> None:
        renderer, stream = rich_renderer(width=_WIDTH)
        feed_renderer(renderer, SUMMARY_DRY_HAS_CLIENT)
        lines = plain_lines(stream)
        assert lines == _expected_console(SUMMARY_DRY_HAS_CLIENT_LINES)
        # The DRY RUN note the file log drops shows in the console title.
        assert "Pearlarr (Sonarr) run complete   (DRY RUN - nothing grabbed)" in lines

    def test_renders_the_rich_summary(self) -> None:
        renderer, stream = rich_renderer(width=_WIDTH)
        feed_renderer(renderer, SUMMARY_RICH)
        assert plain_lines(stream) == _expected_console(SUMMARY_RICH_LINES)

    def test_warning_level_suppresses_info_scan_lines(self) -> None:
        # LOGGER parity: at configured WARNING the INFO scan lines vanish from
        # the console exactly as they vanish from the file.
        renderer, stream = rich_renderer()
        renderer.set_level(logging.WARNING)
        feed_renderer(renderer, SCAN_STARTED_SONARR, CHECKING_FULL, SUMMARY_RICH)
        assert plain_lines(stream) == []

    def test_warning_detail_renders_at_warning_level(self) -> None:
        renderer, stream = rich_renderer()
        renderer.set_level(logging.WARNING)
        detail = TitleDetail(
            label="status", value=StyledValue("size mismatch", Accent.CAUTION), severity=Severity.WARNING
        )
        feed_renderer(renderer, detail)
        assert plain_lines(stream) == ["    status    size mismatch"]

    def test_without_a_console_scan_events_no_op(self) -> None:
        renderer = RichRenderer(lambda: None)
        feed_renderer(renderer, SCAN_STARTED_SONARR, ITEM_STARTED_SONARR, CHECKING_FULL, ACTION_FRESH, SUMMARY_RICH)


class TestTitleIndentedDiagnostics:
    """The generalized position rule: a diagnostic indents while a TITLE or ITEM scope is open (like boot/wait).

    Under ARR_RUN alone it stays column-0.
    """

    _TITLE_SCOPE = ScopeId(ScopeKind.TITLE, 1)

    def _open_item(self, renderer: RichRenderer) -> None:
        feed_renderer(
            renderer,
            ScanStarted(arr=Arr.SONARR, total=1),
            ItemStarted(arr=Arr.SONARR, index=1, total=1, title="Frieren"),
        )

    def test_diagnostic_indents_inside_an_open_title_block(self) -> None:
        renderer, stream = rich_renderer()
        self._open_item(renderer)
        feed_renderer(
            renderer,
            ScopeOpened(scope=self._TITLE_SCOPE, label="entry"),
            Diagnostic(severity=Severity.WARNING, message="tracker down", origin=LOG_NAME),
        )
        assert "  ⚠ tracker down" in plain_lines(stream)

    def test_diagnostic_indents_under_an_open_item_between_titles(self) -> None:
        # Import-flow lines fire between a series' title blocks: they indent
        # with the listing, not the run margin.
        renderer, stream = rich_renderer()
        self._open_item(renderer)
        feed_renderer(renderer, Diagnostic(severity=Severity.WARNING, message="tracker down", origin=LOG_NAME))
        assert "  ⚠ tracker down" in plain_lines(stream)

    def test_scan_finished_returns_diagnostics_to_column_zero(self) -> None:
        # ScanFinished evicts the item (and any title under it): a diagnostic
        # after the listing sits back at the run margin.
        renderer, stream = rich_renderer()
        self._open_item(renderer)
        feed_renderer(
            renderer,
            ScopeOpened(scope=self._TITLE_SCOPE, label="entry"),
            ScopeClosed(scope=self._TITLE_SCOPE),
            ScanFinished(arr=Arr.SONARR),
            Diagnostic(severity=Severity.WARNING, message="tracker down", origin=LOG_NAME),
        )
        assert "⚠ tracker down" in plain_lines(stream)
        assert "  ⚠ tracker down" not in plain_lines(stream)
