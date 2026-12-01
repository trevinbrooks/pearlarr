# pyright: strict
"""What the wait pass reads off a poll, and the words it ends a row with.

A pending import's state, whether another TVDB order explains the files left for a hand import, the download bar a
qBittorrent row gives, and each outcome's kind and the width of its word.
"""

from types import SimpleNamespace

import pytest

from pearlarr.output.console_text import STATE_WIDTH
from pearlarr.releases import EpisodeKey
from pearlarr.wait_types import (
    DownloadProgress,
    HandImportFile,
    LeftForHandImport,
    Outcome,
    OutcomeKind,
    PendingImportState,
    TorrentStatus,
    classify_pending_import,
    download_progress_of,
)

from .builders import HALVES, order_only_hand_import_files
from .wait_fakes import FakeTorrent

EMPTY_BAR = DownloadProgress(0.0, None, None, None, None)
"""No progress, and no speed, eta or bytes to show beside it."""


@pytest.mark.parametrize(
    ("status", "all_done", "state"),
    [
        # A poll reads whether every episode is done only for a complete download.
        pytest.param(TorrentStatus.GONE, False, PendingImportState.GONE, id="the-torrent-is-gone-from-qbittorrent"),
        pytest.param(TorrentStatus.ERRORED, False, PendingImportState.ERRORED, id="the-download-errored"),
        pytest.param(None, False, PendingImportState.DOWNLOADING, id="still-downloading"),
        pytest.param(TorrentStatus.COMPLETE, False, PendingImportState.DOWNLOADED, id="downloaded-an-episode-not-done"),
        pytest.param(TorrentStatus.COMPLETE, True, PendingImportState.IMPORTED, id="downloaded-every-episode-done"),
    ],
)
def test_a_pending_import_takes_its_torrents_state_and_is_imported_only_when_every_episode_is_done(
    status: TorrentStatus | None, all_done: bool, state: PendingImportState
) -> None:
    assert classify_pending_import(status, all_done) is state


@pytest.mark.parametrize(
    ("left", "explained"),
    [
        pytest.param(order_only_hand_import_files(), True, id="dvd-order-halves-and-an-episode-missing"),
        pytest.param(
            order_only_hand_import_files(missing=(), untrusted=(EpisodeKey(4, 1),)),
            True,
            id="dvd-order-halves-and-an-episode-holding-another-groups-file",
        ),
        pytest.param(
            LeftForHandImport(
                files=(order_only_hand_import_files().files[0], HandImportFile(HALVES[1])),
                missing=(EpisodeKey(4, 1),),
            ),
            False,
            id="one-half-not-numbered-by-another-order",
        ),
        pytest.param(order_only_hand_import_files(missing=()), False, id="no-episode-still-needed"),
    ],
)
def test_the_order_explains_files_only_another_tvdb_order_numbers_while_an_episode_is_still_needed(
    left: LeftForHandImport, explained: bool
) -> None:
    assert left.explained_by_order is explained


class TestDownloadBarReading:
    """A qBittorrent row read as the wait screen's download bar: fraction done, speed, eta, bytes done and total."""

    @pytest.mark.parametrize(
        ("row", "bar"),
        [
            pytest.param(
                FakeTorrent(progress=0.64, dlspeed=3_200_000, eta=157, completed=896_000_000, size=1_400_000_000),
                DownloadProgress(0.64, 3_200_000, 157, 896_000_000, 1_400_000_000),
                id="downloading",
            ),
            # qBittorrent writes a whole-number progress with no decimal point.
            pytest.param(FakeTorrent(progress=1), DownloadProgress(1.0, None, None, None, None), id="finished"),
            pytest.param(FakeTorrent(dlspeed=0), EMPTY_BAR, id="stalled"),
            pytest.param(FakeTorrent(eta=8_640_000), EMPTY_BAR, id="no-estimate"),
            pytest.param(
                FakeTorrent(eta=8_639_999),
                DownloadProgress(0.0, None, 8_639_999, None, None),
                id="the-second-before-no-estimate",
            ),
            pytest.param(FakeTorrent(eta=0), EMPTY_BAR, id="under-a-second-left"),
            pytest.param(FakeTorrent(completed=0, size=0), EMPTY_BAR, id="a-magnet-before-its-metadata"),
        ],
    )
    def test_a_reading_from_qbittorrent_shows_its_values_with_zeros_and_no_estimate_as_unknown(
        self, row: FakeTorrent, bar: DownloadProgress
    ) -> None:
        assert download_progress_of(row) == bar

    @pytest.mark.parametrize(
        ("row", "bar"),
        [
            # Loose rows: FakeTorrent's types rule most of these out.
            pytest.param(SimpleNamespace(progress=float("nan")), EMPTY_BAR, id="nan"),
            pytest.param(SimpleNamespace(progress="nan"), EMPTY_BAR, id="nan-as-text"),
            pytest.param(
                SimpleNamespace(progress="0.75"), DownloadProgress(0.75, None, None, None, None), id="a-number-as-text"
            ),
            pytest.param(SimpleNamespace(progress="fast"), EMPTY_BAR, id="text-that-is-no-number"),
            pytest.param(SimpleNamespace(progress=1.5), DownloadProgress(1.0, None, None, None, None), id="past-full"),
            pytest.param(SimpleNamespace(progress=-0.25), EMPTY_BAR, id="below-empty"),
            pytest.param(
                SimpleNamespace(completed=500, size=200),
                DownloadProgress(0.0, None, None, 200, 200),
                id="more-done-than-the-total",
            ),
            pytest.param(
                SimpleNamespace(completed=100),
                DownloadProgress(0.0, None, None, 100, None),
                id="bytes-done-with-no-total",
            ),
            pytest.param(SimpleNamespace(), EMPTY_BAR, id="no-fields"),
        ],
    )
    def test_a_reading_qbittorrent_never_sends_still_gives_a_bar_instead_of_an_error(
        self, row: SimpleNamespace, bar: DownloadProgress
    ) -> None:
        assert download_progress_of(row) == bar


@pytest.mark.parametrize(
    ("kind", "outcomes"),
    [
        pytest.param(OutcomeKind.IMPORTED, {Outcome.IMPORTED}, id="imported"),
        pytest.param(OutcomeKind.FAILED, {Outcome.GONE, Outcome.DOWNLOAD_ERRORED}, id="failed"),
        pytest.param(
            OutcomeKind.LEFT,
            {
                Outcome.DOWNLOAD_TIMED_OUT,
                Outcome.NO_CONTENT_PATH,
                Outcome.STILL_IMPORTING,
                Outcome.SONARR_BUSY,
                Outcome.NOT_READY,
                Outcome.NOTHING_PLACED,
                Outcome.PARTIAL,
                Outcome.ATTEMPT_FAILED,
                Outcome.QBITTORRENT_UNREACHABLE,
            },
            id="left",
        ),
        pytest.param(
            OutcomeKind.IN_PROGRESS,
            {Outcome.IMPORT_IN_PROGRESS, Outcome.AWAITING_IMPORT, Outcome.STILL_DOWNLOADING},
            id="in-progress",
        ),
    ],
)
def test_each_outcome_is_counted_and_colored_as_one_kind(kind: OutcomeKind, outcomes: set[Outcome]) -> None:
    # A row's kind is the count the tally puts it under, and its line's level, color and glyph. A row left is a
    # warning. One in progress is a row a deferred pass leaves under way on purpose, and it isn't.
    assert {outcome for outcome in Outcome if outcome.kind is kind} == outcomes


def test_every_outcome_word_fits_the_state_column_so_its_rows_label_lines_up_with_the_title_rows() -> None:
    # An outcome line pads its word to the state column the title rows use, and a longer word pushes the label right.
    assert [outcome for outcome in Outcome if len(outcome.word) > STATE_WIDTH] == []
