# pyright: strict
"""Direct tests of the wait types: pending import states, the attempt result, poll classification, download progress."""

from types import SimpleNamespace

import pytest

from pearlarr.releases import EpisodeKey
from pearlarr.wait_types import (
    DownloadProgress,
    HandImportFile,
    LeftForHandImport,
    PendingImportState,
    TorrentStatus,
    classify_pending_import,
    download_progress_of,
)

from .builders import HALVES, order_only_hand_import_files


class TestPendingImportStateAndAttemptResult:
    """The shared carried-over status vocabulary + the attempt result value object."""

    @pytest.mark.parametrize(
        ("left", "explained"),
        [
            pytest.param(order_only_hand_import_files(), True, id="both keyed, an episode missing"),
            pytest.param(
                order_only_hand_import_files(missing=(), untrusted=(EpisodeKey(4, 1),)),
                True,
                id="both keyed, an episode holding another file",
            ),
            pytest.param(
                LeftForHandImport(
                    files=(order_only_hand_import_files().files[0], HandImportFile(HALVES[1])),
                    missing=(EpisodeKey(4, 1),),
                ),
                False,
                id="one of two keyed",
            ),
            pytest.param(order_only_hand_import_files(missing=()), False, id="no unfilled episode to name"),
            pytest.param(LeftForHandImport(missing=(EpisodeKey(4, 1),)), False, id="no file"),
        ],
    )
    def test_the_order_explains_only_files_with_order_only_keys_and_a_needed_episode(
        self, left: LeftForHandImport, explained: bool
    ) -> None:
        assert left.explained_by_order is explained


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


class TestSanitizeTorrentDownloadProgress:
    """The download progress sanitizer's clamps and sentinel conversions, numeric strings included."""

    @pytest.mark.parametrize(
        ("progress", "dlspeed", "eta", "completed", "size", "expected"),
        [
            # All-None getattr reads reduce to the empty download progress.
            (None, None, None, None, None, DownloadProgress(0.0, None, None, None, None)),
            # A clean row passes through untouched.
            (0.64, 3_200_000, 130, 1_800, 2_900, DownloadProgress(0.64, 3_200_000, 130, 1_800, 2_900)),
            # NaN progress (float and string) converts to 0.0, not a poisoned bar.
            (float("nan"), 100, 130, 50, 200, DownloadProgress(0.0, 100, 130, 50, 200)),
            ("nan", None, None, None, None, DownloadProgress(0.0, None, None, None, None)),
            # Numeric-string progress parses. Junk converts to 0.0.
            ("0.75", None, None, None, None, DownloadProgress(0.75, None, None, None, None)),
            ("fast", None, None, None, None, DownloadProgress(0.0, None, None, None, None)),
            # Progress clamps to [0, 1] on both ends.
            (1.5, None, None, None, None, DownloadProgress(1.0, None, None, None, None)),
            (-0.25, None, None, None, None, DownloadProgress(0.0, None, None, None, None)),
            # Idle (0) and negative speeds read as "no speed", never a 0 B/s row.
            (0.5, 0, None, None, None, DownloadProgress(0.5, None, None, None, None)),
            (0.5, -5, None, None, None, DownloadProgress(0.5, None, None, None, None)),
            # qBittorrent's 8_640_000 "infinite" eta and a 0/negative eta are unknown.
            # The last finite second still renders.
            (0.5, 100, 8_640_000, None, None, DownloadProgress(0.5, 100, None, None, None)),
            (0.5, 100, 0, None, None, DownloadProgress(0.5, 100, None, None, None)),
            (0.5, 100, 8_639_999, None, None, DownloadProgress(0.5, 100, 8_639_999, None, None)),
            # Zero/negative byte counts are unknown, not empty-progress readings.
            (0.5, None, None, 0, 0, DownloadProgress(0.5, None, None, None, None)),
            (0.5, None, None, -3, -1, DownloadProgress(0.5, None, None, None, None)),
            # An over-count clamps done to the total, never a >100% bar.
            (0.5, None, None, 500, 200, DownloadProgress(0.5, None, None, 200, 200)),
            # Bytes done without a known total still renders.
            (0.5, None, None, 100, None, DownloadProgress(0.5, None, None, 100, None)),
        ],
    )
    def test_edge_inputs(
        self,
        progress: object,
        dlspeed: object,
        eta: object,
        completed: object,
        size: object,
        expected: DownloadProgress,
    ) -> None:
        row = SimpleNamespace(progress=progress, dlspeed=dlspeed, eta=eta, completed=completed, size=size)

        assert download_progress_of(row) == expected

    def test_attrless_row_reduces_to_the_empty_download_progress(self) -> None:
        # The fields are read best-effort off the row: a row lacking them all is the empty download progress.
        assert download_progress_of(object()) == DownloadProgress(0.0, None, None, None, None)
