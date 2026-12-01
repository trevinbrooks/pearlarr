# pyright: strict
"""Which qBittorrent categories a run uses, and which ones the arr watches (`ArrCategoryResolver`).

A category named in config is used as it is, and a blank one means no category. One left out of config comes
from the arr's own qBittorrent download client, read from the arr when a run first needs it. That read also says
which categories the arr watches. qBittorrent says which category holds a torrent, and whether it counts a
category's subcategories as part of it.
"""

from dataclasses import replace

import httpx
import pytest
import qbittorrentapi
import respx

from pearlarr.arr_categories import ArrCategoryResolver, CategorySources, Watch
from pearlarr.config import Arr, ArrSettings
from pearlarr.output import Diagnostic, Severity

from .builders import download_client_json, sonarr_client_fields
from .fakes import QbitCategoryReads, RecordingHub, bind_arr_http, diagnostic_messages

_URL = "http://arr.test"
_CLIENTS = f"{_URL}/api/v3/downloadclient"

_TV_SONARR = download_client_json(sonarr_client_fields("tv-sonarr", "sonarr-done"))
"""Sonarr's qBittorrent client: it adds torrents to tv-sonarr and moves them to sonarr-done once imported."""


def _client(
    grab: str, *, priority: int = 1, enable: bool = True, implementation: str = "QBittorrent"
) -> dict[str, object]:
    """A Sonarr download client that adds torrents to `grab`."""

    return download_client_json(
        sonarr_client_fields(grab), enable=enable, implementation=implementation, priority=priority
    )


def _arr_lists(*clients: dict[str, object]) -> respx.Route:
    """The arr answering the download-client read with `clients`."""

    return respx.get(_CLIENTS).respond(json=list(clients))


def _arr_fails() -> None:
    """The arr failing the download-client read."""

    respx.get(_CLIENTS).respond(500)


def _resolver_and_hub(
    config: ArrSettings | None = None,
    *,
    arr: Arr = Arr.SONARR,
    qbit: QbitCategoryReads | None = None,
) -> tuple[ArrCategoryResolver, RecordingHub]:
    """A resolver built the way a run builds it, and the hub its warnings go to.

    It reads the arr at `_URL`, trying once a question as a run does, and the qBittorrent stub `qbit`.
    """

    http, recording = bind_arr_http(_URL)
    sources = CategorySources(replace(http, retries=0), (qbit or QbitCategoryReads()).client())
    return ArrCategoryResolver(arr, config or ArrSettings(), sources), recording


def _resolver(
    config: ArrSettings | None = None,
    *,
    arr: Arr = Arr.SONARR,
    qbit: QbitCategoryReads | None = None,
) -> ArrCategoryResolver:
    """`_resolver_and_hub`'s resolver, for a test that reads no warning."""

    return _resolver_and_hub(config, arr=arr, qbit=qbit)[0]


class TestTheCategoriesATorrentIsAddedToAndMovedTo:
    """Config comes first, a blank category in config is none, and one left out comes from the arr's client."""

    @respx.mock
    @pytest.mark.parametrize(
        ("config", "categories", "asked"),
        [
            pytest.param(ArrSettings(), ("tv-sonarr", "sonarr-done"), True, id="both-left-out"),
            pytest.param(
                ArrSettings(torrent_category="anime", post_import_category="done"),
                ("anime", "done"),
                False,
                id="both-named",
            ),
            pytest.param(
                ArrSettings(torrent_category="", post_import_category="   "), (None, None), False, id="both-blank"
            ),
            pytest.param(
                ArrSettings(torrent_category="anime"), ("anime", "sonarr-done"), True, id="the-post-import-one-left-out"
            ),
        ],
    )
    def test_config_first_and_the_arrs_client_for_a_category_left_out(
        self, config: ArrSettings, categories: tuple[str | None, str | None], asked: bool
    ) -> None:
        # With both in config the arr is never asked, so such a run works while the arr restarts.
        route = _arr_lists(_TV_SONARR)
        resolver = _resolver(config)

        assert (resolver.grab_category(), resolver.post_import_category()) == categories
        assert route.called is asked

    @respx.mock
    def test_a_radarr_run_reads_its_clients_movie_fields(self) -> None:
        _arr_lists(
            download_client_json(
                [
                    {"name": "movieCategory", "value": "radarr"},
                    {"name": "movieImportedCategory", "value": "radarr-done"},
                ],
            ),
        )
        resolver = _resolver(arr=Arr.RADARR)

        assert (resolver.grab_category(), resolver.post_import_category()) == ("radarr", "radarr-done")


class TestWhenTheArrIsAskedForItsClients:
    """At the first question that needs them, not when the run is set up, and once a run after the arr answers."""

    @respx.mock
    def test_once_a_run_from_the_first_question(self) -> None:
        route = _arr_lists(_TV_SONARR)
        resolver = _resolver()
        assert not route.called

        resolver.grab_category()
        resolver.category_watch("tv-sonarr")

        assert route.call_count == 1

    @respx.mock
    def test_a_failed_try_leaves_the_category_blank_with_a_warning_and_the_next_question_asks_again(self) -> None:
        respx.get(_CLIENTS).mock(side_effect=[httpx.Response(500), httpx.Response(200, json=[_TV_SONARR])])
        resolver, recording = _resolver_and_hub()

        assert resolver.grab_category() is None
        assert resolver.grab_category() == "tv-sonarr"
        assert diagnostic_messages(recording, Severity.WARNING) == [
            (
                "Could not fetch the Sonarr download clients (status code 500) - blank categories stay blank, "
                "and post-import moves and imports from unwatched categories wait"
            ),
        ]


class TestWhichClientIsRead:
    """The enabled qBittorrent client with the lowest priority number, the first listed among equals."""

    @respx.mock
    @pytest.mark.parametrize(
        "clients",
        [
            pytest.param(
                [_client("tv", priority=10), _client("tv-sonarr", priority=1)], id="the-lowest-number-from-behind"
            ),
            pytest.param([_client("tv-sonarr", priority=25), _client("tv", priority=25)], id="the-first-of-equals"),
            pytest.param(
                [_client("tv", enable=False), _client("tv", implementation="Transmission"), _client("tv-sonarr")],
                id="past-a-disabled-client-and-another-kind",
            ),
        ],
    )
    def test_the_enabled_qbittorrent_client_with_the_lowest_priority_number(
        self, clients: list[dict[str, object]]
    ) -> None:
        _arr_lists(*clients)

        assert _resolver().grab_category() == "tv-sonarr"

    @respx.mock
    def test_with_no_enabled_qbittorrent_client_both_stay_blank_without_a_warning(self) -> None:
        _arr_lists(_client("tv-sonarr", enable=False), _client("tv", implementation="Transmission"))
        resolver, recording = _resolver_and_hub()

        assert (resolver.grab_category(), resolver.post_import_category()) == (None, None)
        assert recording.of_type(Diagnostic) == []


class TestTheCategoriesToList:
    """Where a run looks for a torrent it already has: the grab category, and the post-import one when it asks."""

    @respx.mock
    @pytest.mark.parametrize(
        ("config", "with_post_import", "expected"),
        [
            pytest.param(
                ArrSettings(torrent_category="anime", post_import_category="done"), True, ("anime", "done"), id="both"
            ),
            pytest.param(
                ArrSettings(torrent_category="anime", post_import_category="done"), False, ("anime",), id="grab-alone"
            ),
            pytest.param(ArrSettings(torrent_category="anime"), False, ("anime",), id="a-left-out-one-not-asked-for"),
            pytest.param(
                ArrSettings(torrent_category="anime", post_import_category="anime"),
                True,
                ("anime",),
                id="one-name-once",
            ),
            pytest.param(
                ArrSettings(torrent_category="", post_import_category="done"), True, ("done",), id="blank-grab"
            ),
        ],
    )
    def test_config_alone_lists_each_once_and_no_blank(
        self, config: ArrSettings, with_post_import: bool, expected: tuple[str, ...]
    ) -> None:
        # None of these needs the arr's clients, which can't be read here.
        _arr_fails()

        assert _resolver(config).download_categories(with_post_import=with_post_import) == expected

    @respx.mock
    @pytest.mark.parametrize(
        ("config", "with_post_import", "expected"),
        [
            # The configured grab category alone is no answer while the post-import one can't be read.
            pytest.param(
                ArrSettings(torrent_category="anime"), True, ("anime", "sonarr-done"), id="the-post-import-one-left-out"
            ),
            pytest.param(ArrSettings(post_import_category="done"), False, ("tv-sonarr",), id="the-grab-one-left-out"),
        ],
    )
    def test_nothing_to_list_yet_while_a_category_left_to_the_arr_cant_be_read(
        self, config: ArrSettings, with_post_import: bool, expected: tuple[str, ...]
    ) -> None:
        respx.get(_CLIENTS).mock(side_effect=[httpx.Response(500), httpx.Response(200, json=[_TV_SONARR])])
        resolver = _resolver(config)

        assert resolver.download_categories(with_post_import=with_post_import) is None
        assert resolver.download_categories(with_post_import=with_post_import) == expected


class TestWhichCategoriesTheArrWatches:
    """The categories the arr's enabled qBittorrent clients list torrents in, read from the arr and never config.

    Called unwatched wrongly, a download is imported here and then again by the arr.
    """

    @respx.mock
    @pytest.mark.parametrize(
        ("category", "watch"),
        [
            pytest.param("tv-sonarr", Watch.WATCHED, id="the-clients-category"),
            pytest.param("anime", Watch.UNWATCHED, id="the-configured-category"),
            # qBittorrent categories are case-sensitive.
            pytest.param("TV-Sonarr", Watch.UNWATCHED, id="another-case"),
            pytest.param("tv-sonarr-done", Watch.UNWATCHED, id="a-longer-name"),
        ],
    )
    def test_only_the_categories_the_clients_name(self, category: str, watch: Watch) -> None:
        # Torrents are added to anime and Sonarr watches tv-sonarr, so the run's grabs are the unwatched ones.
        _arr_lists(_TV_SONARR)
        resolver = _resolver(ArrSettings(torrent_category="anime"))

        assert resolver.category_watch(category) is watch

    @respx.mock
    def test_every_enabled_client_counts_as_watching(self) -> None:
        _arr_lists(_client("tv-sonarr"), _client("anime"), _client("old", enable=False))
        resolver = _resolver()

        assert resolver.category_watch("anime") is Watch.WATCHED
        assert resolver.category_watch("old") is Watch.UNWATCHED

    @respx.mock
    @pytest.mark.parametrize("blank", ["", "   "], ids=["empty", "whitespace"])
    def test_a_client_with_a_blank_category_watches_every_category(self, blank: str) -> None:
        _arr_lists(_TV_SONARR, _client(blank))

        assert _resolver().category_watch("sonarr-done") is Watch.WATCHED

    @respx.mock
    def test_with_no_qbittorrent_client_found_every_category_counts_as_watched(self) -> None:
        # The arr may be reading qBittorrent some way its client list doesn't show.
        _arr_lists(_client("tv", implementation="Transmission"))

        assert _resolver().category_watch("sonarr-done") is Watch.WATCHED

    @respx.mock
    @pytest.mark.parametrize(
        ("preferences", "watch"),
        [
            pytest.param({"use_subcategories": True}, Watch.WATCHED, id="on"),
            # Nothing in a subcategory is imported here on a guess.
            pytest.param({}, Watch.WATCHED, id="not-reported"),
            pytest.param({"use_subcategories": False}, Watch.UNWATCHED, id="off"),
        ],
    )
    def test_a_subcategory_is_watched_unless_qbittorrent_has_subcategories_off(
        self, preferences: dict[str, object], watch: Watch
    ) -> None:
        _arr_lists(_TV_SONARR)
        resolver = _resolver(qbit=QbitCategoryReads(preferences))

        assert resolver.category_watch("tv-sonarr/done") is watch

    @respx.mock
    def test_an_unreadable_subcategory_setting_leaves_a_subcategory_unread_until_it_reads(self) -> None:
        _arr_lists(_TV_SONARR)
        down = qbittorrentapi.APIConnectionError("down")
        resolver = _resolver(qbit=QbitCategoryReads(down, {"use_subcategories": False}))

        assert resolver.category_watch("tv-sonarr/done") is Watch.UNREAD
        assert resolver.category_watch("tv-sonarr/done") is Watch.UNWATCHED

    @respx.mock
    def test_with_the_arrs_clients_unreadable_a_category_is_unread_whatever_config_names(self) -> None:
        # No stand-in from config here, unlike a move's question: a wrong answer imports a download twice.
        _arr_fails()

        assert _resolver(ArrSettings(torrent_category="anime")).category_watch("sonarr-done") is Watch.UNREAD


@respx.mock
@pytest.mark.parametrize(
    ("category", "watch"),
    [
        pytest.param("manual", Watch.UNWATCHED, id="another-category"),
        pytest.param("", Watch.UNWATCHED, id="uncategorized"),
        pytest.param("tv-sonarr", Watch.WATCHED, id="the-watched-category"),
        pytest.param(None, Watch.UNREAD, id="no-such-torrent"),
        pytest.param(qbittorrentapi.APIConnectionError("down"), Watch.UNREAD, id="failed-read"),
    ],
)
def test_a_torrent_is_watched_by_the_category_qbittorrent_holds_it_in(
    category: str | Exception | None, watch: Watch
) -> None:
    _arr_lists(_TV_SONARR)

    assert _resolver(qbit=QbitCategoryReads(category=category)).torrent_watch("h") is watch


class TestWhetherAMoveLeavesWhatTheArrWatches:
    """Whether the post-import move takes a torrent out of every category the arr watches.

    Then the arr's queue record clears on its own, so the explicit removal, which leaves a lasting "ignored" mark
    in the arr's history, is skipped. Called unwatched wrongly, the queue record stays.
    """

    @respx.mock
    def test_a_move_out_of_the_watched_category_leaves_and_one_into_it_does_not(self) -> None:
        _arr_lists(_TV_SONARR)
        resolver = _resolver()

        assert resolver.is_unwatched("sonarr-done") is True
        assert resolver.is_unwatched("tv-sonarr") is False

    @respx.mock
    def test_the_arrs_clients_decide_over_the_configured_category(self) -> None:
        # A client with a blank category lists every torrent, so no move leaves, whatever torrents are added to.
        _arr_lists(_client(""))

        assert _resolver(ArrSettings(torrent_category="anime")).is_unwatched("sonarr-done") is False

    @respx.mock
    def test_with_the_arrs_clients_unreadable_the_configured_category_stands_in(self) -> None:
        # One failed read can't force the explicit removal, and its lasting mark, on a run with its own category.
        _arr_fails()
        resolver = _resolver(ArrSettings(torrent_category="anime"))

        assert resolver.is_unwatched("sonarr-done") is True
        assert resolver.is_unwatched("anime") is False

    @respx.mock
    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(ArrSettings(), id="left-out"),
            pytest.param(ArrSettings(torrent_category=""), id="blank"),
        ],
    )
    def test_with_the_arrs_clients_unreadable_and_no_category_configured_no_move_leaves(
        self, config: ArrSettings
    ) -> None:
        # Nothing is known, so the explicit removal runs.
        _arr_fails()

        assert _resolver(config).is_unwatched("sonarr-done") is False

    @respx.mock
    @pytest.mark.parametrize(
        ("preferences", "unwatched"),
        [
            pytest.param({"use_subcategories": False}, True, id="off"),
            pytest.param(qbittorrentapi.APIConnectionError("down"), False, id="unreadable"),
        ],
    )
    def test_a_move_into_a_subcategory_leaves_only_with_qbittorrents_subcategories_off(
        self, preferences: dict[str, object] | Exception, unwatched: bool
    ) -> None:
        _arr_lists(_TV_SONARR)
        resolver = _resolver(qbit=QbitCategoryReads(preferences))

        assert resolver.is_unwatched("tv-sonarr/done") is unwatched
