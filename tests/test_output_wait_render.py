# pyright: strict
"""Tests for the wait screen's lines and live box (`output.wait_lines`).

A console that can't redraw gets a start line, then a "still waiting" line every interval. Every console gets an
outcome line for each finished row, with its note and the files left for a hand import, and the closing tally. A
console that can redraw gets the live box: its header, and the running rows in order, as many as the terminal's
height allows. How the renderers print these is in test_output_wait_region and test_output_line_renderers.
"""

import logging

import pytest

from pearlarr.console_features import ConsoleFeatures, detect_features
from pearlarr.output import Phase, RowFinished, TorrentView, WaitFinished, WaitKind, WaitSnapshot, WaitStarted
from pearlarr.output.console_lines import ConsoleLine
from pearlarr.output.console_text import KeyValue, SeparatorRule, StyledLine
from pearlarr.output.wait_lines import (
    ProgressLineThrottle,
    RowModel,
    hand_import_sentences,
    live_model,
    row_finished_lines,
    row_finished_note,
    sparkline,
    wait_progress_line,
    wait_start_line,
    wait_tally_lines,
)
from pearlarr.releases import EpisodeKey, OrderOnlyKey
from pearlarr.wait_types import NO_HAND_IMPORT_FILES, HandImportFile, LeftForHandImport, Outcome

from .builders import SEP, files_left_for_hand_import, order_only_hand_import_files

_MIB = 1024 * 1024


def _box_console(*, width: int = 100, height: int = 40, can_unicode: bool = True) -> ConsoleFeatures:
    """A color console that can redraw, so it shows the live box."""

    return ConsoleFeatures(can_redraw=True, can_color=True, can_unicode=can_unicode, width=width, height=height)


def _download(
    label: str,
    *,
    done: int = 1024 * _MIB,
    total: int = 2048 * _MIB,
    speed_bps: int | None = 2 * _MIB,
    eta_s: int | None = 512,
    history: tuple[int, ...] = (2 * _MIB,),
) -> TorrentView:
    """A polled download, by default half of 2 GB in at 2 MB/s."""

    return TorrentView(
        key=label,
        label=label,
        phase=Phase.DOWNLOADING,
        fraction=done / total,
        speed_bps=speed_bps,
        eta_s=eta_s,
        bytes_done=done,
        bytes_total=total,
        speed_history=history,
    )


def _import(label: str, *, command_issued: bool = True, elapsed_s: float = 0.0) -> TorrentView:
    """An import with no whole file map, so no files count."""

    return TorrentView(
        key=label,
        label=label,
        phase=Phase.IMPORTING,
        fraction=1.0,
        phase_elapsed_s=elapsed_s,
        command_issued=command_issued,
    )


def _not_polled(label: str) -> TorrentView:
    return TorrentView(key=label, label=label)


def _finished(label: str) -> TorrentView:
    return TorrentView(key=label, label=label, phase=Phase.FINISHED, outcome=Outcome.IMPORTED)


def _row_finished(
    outcome: Outcome,
    *,
    label: str = "Show",
    files: int | None = None,
    waited_s: float = 0.0,
    left_for_hand_import: LeftForHandImport = NO_HAND_IMPORT_FILES,
) -> RowFinished:
    return RowFinished(
        label=label, outcome=outcome, files=files, waited_s=waited_s, left_for_hand_import=left_for_hand_import
    )


# --- when "still waiting" prints -----------------------------------------------------------


class TestProgressLineThrottle:
    """A console that can't redraw prints "still waiting" an interval into the pass, then an interval after each line."""

    def test_a_late_line_moves_the_next_one_a_whole_interval_on(self) -> None:
        throttle = ProgressLineThrottle()
        throttle.start(300.0)
        # The line due at 600 comes at 650, so the next is due at 950, not at 900.
        polls = (0.0, 299.0, 300.0, 599.0, 650.0, 940.0, 950.0)

        printed_at = [elapsed for elapsed in polls if throttle.fire(elapsed)]

        assert printed_at == [300.0, 650.0, 950.0]

    def test_a_second_pass_counts_from_its_own_start(self) -> None:
        throttle = ProgressLineThrottle()
        throttle.start(300.0)
        throttle.fire(0.0)
        throttle.fire(650.0)  # the first pass's line comes late, so its next is due at 950
        throttle.start(300.0)

        printed_at = [elapsed for elapsed in (0.0, 300.0) if throttle.fire(elapsed)]

        assert printed_at == [300.0]


# --- the lines ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "one", "two"),
    [
        (
            WaitKind.BLOCKING,
            "Waiting on 1 download to complete and import...",
            "Waiting on 2 downloads to complete and import...",
        ),
        (
            WaitKind.DEFERRED,
            "Looking at 1 pending import from earlier runs...",
            "Looking at 2 pending imports from earlier runs...",
        ),
    ],
)
def test_start_line_words_and_pluralizes_by_kind(kind: WaitKind, one: str, two: str) -> None:
    line = wait_start_line(WaitStarted(total=1, progress_line_s=300.0, kind=kind))
    assert line.message == one
    assert line.payload is None
    assert wait_start_line(WaitStarted(total=2, progress_line_s=300.0, kind=kind)).message == two


def test_the_progress_line_counts_the_running_rows_by_phase() -> None:
    snapshot = WaitSnapshot(
        (
            _finished("A"),
            _download("B"),
            _download("C"),
            _download("D"),
            _import("E"),
            _import("F"),
            _not_polled("G"),
        ),
        elapsed_s=300.0,
    )

    assert wait_progress_line(snapshot) == ConsoleLine(
        logging.INFO, "  still waiting · 3 downloading · 2 importing · 1 not polled · 5m 00s"
    )


@pytest.mark.parametrize(
    ("outcome", "level", "style"),
    [
        pytest.param(Outcome.IMPORTED, logging.INFO, "green", id="imported"),
        pytest.param(Outcome.IMPORT_IN_PROGRESS, logging.INFO, "grey50", id="in progress"),
        pytest.param(Outcome.DOWNLOAD_TIMED_OUT, logging.WARNING, "yellow", id="left"),
        pytest.param(Outcome.DOWNLOAD_ERRORED, logging.ERROR, "bold red", id="failed"),
    ],
)
def test_an_outcome_line_prints_at_its_kinds_level_in_its_kinds_color(outcome: Outcome, level: int, style: str) -> None:
    [line] = row_finished_lines(_row_finished(outcome), _box_console())

    assert (line.level, line.payload) == (level, StyledLine(style=style))


def test_a_colorless_console_prints_an_outcome_line_plain() -> None:
    [line] = row_finished_lines(_row_finished(Outcome.DOWNLOAD_ERRORED), detect_features(None))

    assert line.payload == StyledLine(style="")


@pytest.mark.parametrize(
    ("event", "note"),
    [
        pytest.param(
            _row_finished(Outcome.NOTHING_PLACED, left_for_hand_import=files_left_for_hand_import("a.mkv", "b.mkv")),
            "2 unplaced files · import by hand in Sonarr",
            id="nothing placed",
        ),
        pytest.param(
            _row_finished(Outcome.PARTIAL, left_for_hand_import=files_left_for_hand_import("a.mkv", "b.mkv")),
            "2 files left for hand import in Sonarr",
            id="some files left",
        ),
        pytest.param(_row_finished(Outcome.IMPORTED, files=1, waited_s=60.0), "1 file · 1m 00s", id="imported"),
        pytest.param(_row_finished(Outcome.IMPORTED, waited_s=192.0), "3m 12s", id="imported, files count unknown"),
        pytest.param(_row_finished(Outcome.IMPORTED, waited_s=0.4), "", id="imported within a second, count unknown"),
        pytest.param(_row_finished(Outcome.IMPORT_IN_PROGRESS), "picked up again next run", id="in progress"),
        pytest.param(_row_finished(Outcome.DOWNLOAD_TIMED_OUT), "left for the next run", id="left"),
        pytest.param(_row_finished(Outcome.GONE), "no longer tracked · title checked again next run", id="gone"),
    ],
)
def test_an_outcome_lines_note_says_what_the_row_did_or_what_comes_next(event: RowFinished, note: str) -> None:
    assert row_finished_note(event) == note


_SEVERAL = order_only_hand_import_files(
    missing=(EpisodeKey(4, 1), EpisodeKey(4, 2)), untrusted=(EpisodeKey(4, 5), EpisodeKey(4, 6))
)


@pytest.mark.parametrize(
    ("left", "note", "lead"),
    [
        pytest.param(
            order_only_hand_import_files(),
            "S04 E01 still missing in Sonarr",
            "S04 E01 is still missing in Sonarr.",
            id="one missing",
        ),
        pytest.param(
            order_only_hand_import_files(missing=(), untrusted=(EpisodeKey(4, 1),)),
            "S04 E01 has a file that isn't from a trusted group",
            "S04 E01 has a file in Sonarr, but it isn't from a trusted group.",
            id="one holding another file",
        ),
        pytest.param(
            _SEVERAL,
            f"S04 E01-E02 still missing in Sonarr{SEP}S04 E05-E06 have files that aren't from a trusted group",
            "S04 E01-E02 are still missing in Sonarr. "
            "S04 E05-E06 have files in Sonarr, but they aren't from a trusted group.",
            id="several of each",
        ),
    ],
)
def test_an_order_only_pending_import_leads_with_its_still_needed_episodes(
    left: LeftForHandImport, note: str, lead: str
) -> None:
    assert row_finished_note(_row_finished(Outcome.PARTIAL, left_for_hand_import=left)) == note
    assert hand_import_sentences(Outcome.PARTIAL, left)[0] == lead


def test_a_lone_order_only_file_reads_in_the_singular() -> None:
    name = "[grp] Show Ending S1 - 01 [ABCD1234].mkv"
    left = LeftForHandImport(
        files=(HandImportFile(name, OrderOnlyKey("dvd", EpisodeKey(7, 1))),), missing=(EpisodeKey(4, 1),)
    )
    assert hand_import_sentences(Outcome.PARTIAL, left)[1] == (
        "This torrent is numbered by the DVD order, and 1 of its files is one of the DVD episodes "
        "that aren't in Sonarr's list, so Pearlarr can't tell where it belongs"
    )


def test_files_keyed_by_two_orders_name_both_orders() -> None:
    files = (
        HandImportFile("a.mkv", OrderOnlyKey("dvd", EpisodeKey(7, 1))),
        HandImportFile("b.mkv", OrderOnlyKey("altdvd", EpisodeKey(3, 1))),
    )
    left = LeftForHandImport(files=files, missing=(EpisodeKey(4, 1),))
    assert hand_import_sentences(Outcome.PARTIAL, left)[1].startswith(
        "This torrent is numbered by the DVD and alternate DVD orders, and 2 of its files are"
    )


def test_an_order_only_row_says_why_then_lists_each_file_behind_its_key() -> None:
    event = _row_finished(
        Outcome.PARTIAL, label="Show Ending · grp · S04 E01-E12", left_for_hand_import=order_only_hand_import_files()
    )
    lines = row_finished_lines(event, detect_features(None))
    assert [line.message for line in lines] == [
        "  ~ partial     Show Ending · grp · S04 E01-E12  (S04 E01 still missing in Sonarr)",
        "    reason      this torrent is numbered by the DVD order, and 2 of its files are DVD episodes",
        "                that aren't in Sonarr's list, so Pearlarr can't tell where they belong",
        "    files       DVD S07E01  [grp] Show Ending S1 - 01 [ABCD1234].mkv",
        "                DVD S07E02  [grp] Show Ending S1 - 02 [ABCD1234].mkv",
    ]
    assert {line.level for line in lines} == {logging.WARNING}


def test_an_order_only_rows_reason_takes_the_outcome_lines_color_and_its_files_stay_plain() -> None:
    event = _row_finished(Outcome.PARTIAL, left_for_hand_import=order_only_hand_import_files())

    rows = [line.payload for line in row_finished_lines(event, _box_console())[1:]]

    assert [(row.key, row.value_style) for row in rows if isinstance(row, KeyValue)] == [
        ("reason", "yellow"),
        ("", "yellow"),
        ("files", None),
        ("", None),
    ]


@pytest.mark.parametrize(
    ("count", "rows"),
    [
        pytest.param(
            5,
            [
                "    files       [grp] Show - Part 01.mkv",
                "                [grp] Show - Part 02.mkv",
                "                [grp] Show - Part 03.mkv",
                "                [grp] Show - Part 04.mkv",
                "                [grp] Show - Part 05.mkv",
            ],
            id="five files",
        ),
        pytest.param(
            6,
            [
                "    files       [grp] Show - Part 01.mkv",
                "                [grp] Show - Part 02.mkv",
                "                [grp] Show - Part 03.mkv",
                "                [grp] Show - Part 04.mkv",
                "                [grp] Show - Part 05.mkv",
                "                ... +1 more",
            ],
            id="six files",
        ),
    ],
)
def test_a_row_left_for_hand_import_names_five_files_and_counts_the_rest(count: int, rows: list[str]) -> None:
    names = [f"[grp] Show - Part {n:02d}.mkv" for n in range(1, count + 1)]
    event = _row_finished(Outcome.NOTHING_PLACED, left_for_hand_import=files_left_for_hand_import(*names))

    lines = row_finished_lines(event, detect_features(None))

    assert [line.message for line in lines[1:]] == rows


@pytest.mark.parametrize(
    ("missing", "first"),
    [
        pytest.param((EpisodeKey(0, 2), EpisodeKey(0, 3)), ["OAD 01", "OAD 02", "01", "02", "03"], id="specials"),
        pytest.param((EpisodeKey(1, 1), EpisodeKey(0, 2)), ["01", "02", "03", "04", "05"], id="a-season-too"),
    ],
)
def test_files_marked_as_specials_come_first_when_a_row_needs_nothing_but_specials(
    missing: tuple[EpisodeKey, ...], first: list[str]
) -> None:
    # A season pack with its OADs beside it, in SeaDex's order.
    numbers = [*(f"{n:02d}" for n in range(1, 25)), "OAD 01", "OAD 02"]
    left = files_left_for_hand_import(
        *(f"[Asakura] Tensei Shitara Slime Datta Ken Season 1 {number} [BDRip].mkv" for number in numbers),
        missing=missing,
    )

    lines = row_finished_lines(_row_finished(Outcome.NOTHING_PLACED, left_for_hand_import=left), detect_features(None))

    shown = [f"[Asakura] Tensei Shitara Slime Datta Ken Season 1 {number} [BDRip].mkv" for number in first]
    assert [line.message.removeprefix("    files").strip() for line in lines[1:]] == [*shown, "... +21 more"]


def test_a_mixed_pending_import_keeps_its_count_and_keys_the_order_only_file() -> None:
    left = LeftForHandImport(
        files=(order_only_hand_import_files().files[0], HandImportFile("[grp] Show Ending S1 - 05 [ABCD1234].mkv"))
    )
    lines = row_finished_lines(_row_finished(Outcome.PARTIAL, left_for_hand_import=left), detect_features(None))
    assert [line.message for line in lines] == [
        "  ~ partial     Show  (2 files left for hand import in Sonarr)",
        "    files       DVD S07E01  [grp] Show Ending S1 - 01 [ABCD1234].mkv",
        "                [grp] Show Ending S1 - 05 [ABCD1234].mkv",
    ]


@pytest.mark.parametrize(
    ("finished", "tally"),
    [
        pytest.param(
            WaitFinished(imported=3, left=0, failed=0, elapsed_s=600.0, in_progress=0, kind=WaitKind.BLOCKING),
            "  wait complete · 3 imported · 10m 00s",
            id="every row imported",
        ),
        pytest.param(
            WaitFinished(imported=1, left=2, failed=1, elapsed_s=600.0, in_progress=0, kind=WaitKind.BLOCKING),
            "  wait complete · 1 imported · 2 left · 1 failed · 10m 00s",
            id="some of each",
        ),
        pytest.param(
            WaitFinished(imported=0, left=0, failed=1, elapsed_s=600.0, in_progress=0, kind=WaitKind.BLOCKING),
            "  wait complete · 0 imported · 1 failed · 10m 00s",
            id="only a failure",
        ),
        pytest.param(
            WaitFinished(imported=0, left=0, failed=0, elapsed_s=4.0, in_progress=2, kind=WaitKind.DEFERRED),
            "  wait complete · 0 imported · 2 in progress · 4s",
            id="a deferred pass with only imports in progress",
        ),
    ],
)
def test_the_tally_counts_each_kind_of_finish_under_a_rule(finished: WaitFinished, tally: str) -> None:
    rule, line = wait_tally_lines(finished)

    assert (rule.payload, line.message) == (SeparatorRule(char="-"), tally)


# --- the live box ---------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "left"), [(WaitKind.BLOCKING, "waiting 0/3"), (WaitKind.DEFERRED, "looking 0/3")])
def test_a_pass_opens_its_header_with_its_verb_and_no_row_done(kind: WaitKind, left: str) -> None:
    opening = WaitSnapshot((_not_polled("A"), _not_polled("B"), _not_polled("C")))

    assert live_model(opening, _box_console(), kind).left_text == left


@pytest.mark.parametrize(
    ("torrents", "left", "right"),
    [
        pytest.param(
            (
                _finished("A"),
                _download("B", done=512 * _MIB, total=1024 * _MIB, speed_bps=2 * _MIB, eta_s=256),
                _download("C", done=768 * _MIB, total=1024 * _MIB, speed_bps=1 * _MIB, eta_s=256),
                _import("D"),
            ),
            "waiting 1/4",
            "5m 00s · ↓ 3.0 MB/s · ~4m left · 1 importing",
            id="one done, two downloading, one importing",
        ),
        pytest.param(
            (_download("A", speed_bps=None, eta_s=None), _download("B", speed_bps=None, eta_s=None)),
            "waiting 0/2",
            "5m 00s",
            id="every download stalled",
        ),
        pytest.param(
            (_download("A", done=2047 * _MIB, total=2048 * _MIB, speed_bps=2 * _MIB, eta_s=1),),
            "waiting 0/1",
            "5m 00s · ↓ 2.0 MB/s",
            id="a download in its last second",
        ),
    ],
)
def test_the_header_counts_rows_done_and_adds_up_the_downloads_speed_and_time_left(
    torrents: tuple[TorrentView, ...], left: str, right: str
) -> None:
    model = live_model(WaitSnapshot(torrents, elapsed_s=300.0), _box_console(), WaitKind.BLOCKING)

    assert (model.left_text, model.right_text) == (left, right)


def test_the_header_bar_counts_finished_and_importing_rows_whole_and_a_download_by_its_progress() -> None:
    snapshot = WaitSnapshot(
        (_finished("A"), _import("B"), _download("C", done=1024 * _MIB, total=2048 * _MIB), _not_polled("D"))
    )

    assert live_model(snapshot, _box_console(), WaitKind.BLOCKING).overall_fraction == 0.625


def test_the_box_lists_imports_then_downloads_soonest_first_then_rows_not_polled() -> None:
    snapshot = WaitSnapshot(
        (
            _not_polled("Not polled"),
            _download("Stalled", speed_bps=None, eta_s=None),
            _download("Done in 10m", eta_s=600),
            _finished("Imported"),
            _download("Done in 2m", eta_s=130),
            _import("Importing"),
        )
    )

    rows = live_model(snapshot, _box_console(), WaitKind.BLOCKING).rows

    assert [row.label for row in rows] == ["Importing", "Done in 2m", "Done in 10m", "Stalled", "Not polled"]


@pytest.mark.parametrize(
    ("height", "shown", "overflow"),
    [
        pytest.param(24, 12, "+ 1 not polled", id="24 rows, the most shown"),
        pytest.param(16, 8, "+ 4 more downloading · 1 not polled", id="16 rows"),
        pytest.param(10, 4, "+ 1 more importing · 7 more downloading · 1 not polled", id="10 rows, the fewest shown"),
    ],
)
def test_the_terminal_height_decides_how_many_rows_show_and_the_overflow_line_counts_the_rest(
    height: int, shown: int, overflow: str
) -> None:
    # Thirteen running rows: five imports, seven downloads and one row not yet polled.
    backlog = WaitSnapshot(
        (
            *(_import(f"Import {n}") for n in range(1, 6)),
            *(_download(f"Download {n}", eta_s=60 * n) for n in range(1, 8)),
            _not_polled("Not polled"),
        )
    )

    model = live_model(backlog, _box_console(height=height), WaitKind.BLOCKING)

    assert (len(model.rows), model.overflow) == (shown, overflow)


@pytest.mark.parametrize(
    ("download", "row"),
    [
        pytest.param(
            _download("Show", done=1024 * _MIB, total=2048 * _MIB, speed_bps=2 * _MIB, eta_s=512),
            RowModel(
                label="Show",
                phase=Phase.DOWNLOADING,
                fraction=0.5,
                count="50%",
                speed="2.0 MB/s",
                time="~8m",
                size="2.0 GB",
                show_bar=True,
            ),
            id="downloading",
        ),
        pytest.param(
            _download("Show", done=1024 * _MIB, total=2048 * _MIB, speed_bps=None, eta_s=None),
            RowModel(
                label="Show",
                phase=Phase.DOWNLOADING,
                fraction=0.5,
                count="50%",
                speed="stalled",
                size="2.0 GB",
                show_bar=True,
            ),
            id="stalled",
        ),
    ],
)
def test_a_download_row_shows_its_percent_rate_eta_and_whole_size(download: TorrentView, row: RowModel) -> None:
    assert live_model(WaitSnapshot((download,)), _box_console(), WaitKind.BLOCKING).rows == (row,)


def test_an_import_with_a_whole_file_map_shows_its_files_count_on_a_bar_before_a_file_is_in() -> None:
    first_import = TorrentView(
        "h", "Show", Phase.IMPORTING, fraction=0.0, phase_elapsed_s=64.0, import_done=0, import_total=12
    )

    assert live_model(WaitSnapshot((first_import,)), _box_console(), WaitKind.BLOCKING).rows == (
        RowModel(label="Show", phase=Phase.IMPORTING, fraction=0.0, count="0/12", time="1m 04s", show_bar=True),
    )


@pytest.mark.parametrize(
    ("view", "row"),
    [
        pytest.param(
            _import("Show", command_issued=False, elapsed_s=10.0),
            RowModel(label="Show", phase=Phase.IMPORTING, fraction=1.0, status="importing", time="10s"),
            id="an import before its command",
        ),
        pytest.param(
            _import("Show", command_issued=True, elapsed_s=10.0),
            RowModel(label="Show", phase=Phase.IMPORTING, fraction=1.0, status="copying", time="10s"),
            id="an import copying",
        ),
        pytest.param(
            _not_polled("Show"),
            RowModel(label="Show", phase=Phase.NOT_POLLED, fraction=0.0, status="not polled"),
            id="not polled",
        ),
    ],
)
def test_a_row_with_no_bar_says_in_a_word_what_it_is_waiting_on(view: TorrentView, row: RowModel) -> None:
    assert live_model(WaitSnapshot((view,)), _box_console(), WaitKind.BLOCKING).rows == (row,)


@pytest.mark.parametrize(
    ("history", "bars"),
    [
        pytest.param((0, 1_200_000, 2_200_000, 3_200_000), "▁▄▆█", id="speeding up"),
        pytest.param((3_200_000, 3_200_000, 3_200_000), "███", id="steady"),
        pytest.param((0, 0, 0), "▁▁▁", id="stalled"),
    ],
)
def test_a_sparkline_draws_each_sample_against_the_fastest_in_its_window(history: tuple[int, ...], bars: str) -> None:
    assert sparkline(history) == bars


@pytest.mark.parametrize(
    ("console", "history", "speed"),
    [
        pytest.param(_box_console(width=80), (0, 2 * _MIB), "▁█ 2.0 MB/s", id="two polls at 80 columns"),
        pytest.param(_box_console(width=79), (0, 2 * _MIB), "2.0 MB/s", id="under 80 columns"),
        pytest.param(_box_console(can_unicode=False), (0, 2 * _MIB), "2.0 MB/s", id="ascii"),
        pytest.param(_box_console(), (2 * _MIB,), "2.0 MB/s", id="one poll"),
    ],
)
def test_a_download_leads_its_rate_with_a_sparkline_after_two_polls_on_a_wide_unicode_console(
    console: ConsoleFeatures, history: tuple[int, ...], speed: str
) -> None:
    download = _download("Show", speed_bps=2 * _MIB, history=history)

    assert live_model(WaitSnapshot((download,)), console, WaitKind.BLOCKING).rows[0].speed == speed
