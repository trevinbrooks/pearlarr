# pyright: strict
"""Direct tests for the release helpers: the infohash spelling, the order-only episode key and a placed episode."""

import pytest

from pearlarr.releases import EpisodeKey, OrderOnlyKey, PlacedEpisode, PrintedKey, Release, normalized_infohash

# --- normalized_infohash ------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  ABCDEF0123  ", "abcdef0123"),
        ("abcdef0123", "abcdef0123"),
        ("   ", None),
        ("", None),
        (None, None),
    ],
)
def test_normalized_infohash_is_stripped_lowercase_or_none(raw: str | None, expected: str | None) -> None:
    assert normalized_infohash(raw) == expected


def test_a_release_has_its_hash_in_that_spelling_from_the_start() -> None:
    assert Release(infohash="  ABCDEF0123  ").infohash == "abcdef0123"


# --- OrderOnlyKey -------------------------------------------------------------


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        ("dvd", "DVD S07E01"),
        ("altdvd", "alternate DVD S07E01"),
        ("alttwo", "second alternate S07E01"),
        ("regional", "regional S07E01"),
    ],
)
def test_an_order_only_key_is_labelled_under_its_orders_name(order: str, expected: str) -> None:
    assert OrderOnlyKey(order, EpisodeKey(7, 1)).label == expected


def test_an_order_only_key_survives_its_json_form() -> None:
    key = OrderOnlyKey("dvd", EpisodeKey(7, 1))

    assert key.to_json() == {"order": "dvd", "season": 7, "episode": 1}
    assert OrderOnlyKey.from_json(key.to_json()) == key


def test_two_placed_episodes_that_differ_only_in_the_number_they_print_by_are_equal() -> None:
    as_aired = PlacedEpisode(2, 1, 10, printed=PrintedKey(EpisodeKey(2, 1)))
    as_listed = PlacedEpisode(2, 1, 10, printed=PrintedKey(EpisodeKey(1, 4)))

    assert {as_aired, as_listed} == {as_aired}
