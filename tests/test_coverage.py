# pyright: strict
"""Characterization tests for the episode-coverage formatting and reading helpers.

These helpers live in `coverage.py`.
"""

import pytest

from pearlarr.coverage import coverage_keys, coverage_of_episodes, coverage_string, printed_coverage
from pearlarr.releases import EpisodeKey, PrintedKey

from .builders import sonarr_ep


class TestCoverageString:
    """`coverage_string` renders episode keys season by season in order, each season's episodes as ranges."""

    def test_no_keys_is_blank(self) -> None:
        assert coverage_string([]) == ""

    def test_one_season(self) -> None:
        assert coverage_string([EpisodeKey(1, 1), EpisodeKey(1, 2)]) == "S01 E01-E02"

    def test_seasons_run_in_order(self) -> None:
        keys = [EpisodeKey(2, 1), EpisodeKey(0, 10), EpisodeKey(2, 2)]
        assert coverage_string(keys) == "S00 E10, S02 E01-E02"

    def test_a_key_given_twice_counts_once(self) -> None:
        assert coverage_string([EpisodeKey(1, 1), EpisodeKey(1, 1)]) == "S01 E01"


class TestCoverageKeys:
    """`coverage_keys` reads a `coverage_string` text back into its episodes, and nothing else."""

    @pytest.mark.parametrize(
        ("coverage", "keys"),
        [
            pytest.param("S21 E100", (EpisodeKey(21, 100),), id="one-episode"),
            pytest.param("S01 E01-E02, E07", (EpisodeKey(1, 1), EpisodeKey(1, 2), EpisodeKey(1, 7)), id="a-gap"),
            pytest.param(
                "S00 E10, S02 E01-E02", (EpisodeKey(0, 10), EpisodeKey(2, 1), EpisodeKey(2, 2)), id="several-seasons"
            ),
        ],
    )
    def test_reads_back_the_episodes_it_names(self, coverage: str, keys: tuple[EpisodeKey, ...]) -> None:
        assert coverage_keys(coverage) == keys

    @pytest.mark.parametrize(
        "coverage",
        [
            pytest.param("S01 E01-E12, aired S02 E13", id="an-aired-part"),
            pytest.param("E07", id="no-season"),
        ],
    )
    def test_text_not_made_of_its_runs_reads_as_none(self, coverage: str) -> None:
        assert coverage_keys(coverage) is None


class TestPrintedCoverage:
    """`printed_coverage` renders Sonarr's numbers, then the aired numbers of episodes Sonarr has no row for."""

    def test_the_aired_numbers_follow_sonarrs_behind_one_label(self) -> None:
        keys = [
            PrintedKey(EpisodeKey(2, 13), aired=True),
            PrintedKey(EpisodeKey(1, 1)),
            PrintedKey(EpisodeKey(2, 14), aired=True),
            PrintedKey(EpisodeKey(1, 2)),
        ]
        assert printed_coverage(keys) == "S01 E01-E02, aired S02 E13-E14"


class TestCoverageOfEpisodes:
    """`coverage_of_episodes` is the coverage string of Sonarr episodes."""

    def test_no_episodes_is_blank(self) -> None:
        assert coverage_of_episodes([]) == ""

    def test_reads_each_episodes_numbers(self) -> None:
        assert coverage_of_episodes([sonarr_ep(1, 3), sonarr_ep(1, 4), sonarr_ep(0, 2)]) == "S00 E02, S01 E03-E04"

    def test_an_episode_without_its_numbers_is_left_out(self) -> None:
        assert coverage_of_episodes([sonarr_ep(None, None), sonarr_ep(1, 3)]) == "S01 E03"
