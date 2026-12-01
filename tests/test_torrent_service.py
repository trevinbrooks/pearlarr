# pyright: strict
"""Tests for the torrent service: a release's torrent found in qBittorrent, or added to it.

A run first marks each of a title's releases whose exact files another torrent in the arr's categories already has, a
cross-seed. A grab then asks qBittorrent for the release's torrent, the cross-seed when the release is marked. Only
when qBittorrent doesn't have it does the grab read the release's tracker for a link and add that.

qBittorrent is `_Qbit`, a fake of the SDK client the service is given. The trackers answer over respx.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import cast

import httpx
import pytest
import qbittorrentapi
import respx
from qbittorrentapi.torrents import TorrentsAddedMetadata
from seadex import Tracker

from pearlarr.arr_categories import ArrCategoryResolver, CategorySources
from pearlarr.arr_run_services import ArrRunServices
from pearlarr.arr_run_state import ArrRunState
from pearlarr.config import Arr, ArrSettings
from pearlarr.output import Severity
from pearlarr.releases import GroupReleases, Release
from pearlarr.torrent_service import AddResult, AddStatus, TorrentAddError, TorrentService
from pearlarr.tracker_links import ANIMETOSHO_FEED_URL, TrackerPageError
from pearlarr.wait_types import ImportWaitMode

from .builders import (
    download_client_json,
    make_categories,
    make_config,
    make_entry_record,
    make_release,
    make_run_deps,
    make_torrent_record,
    sonarr_client_fields,
)
from .fakes import bind_arr_http, diagnostic_messages, install_recording_hub
from .http_mock import nyaa_disposition, nyaa_lacks_torrents, serve_named_nyaa_torrents, serve_nyaa_torrents

_HASH = "a" * 40
"""SeaDex's hash for the release a test adds."""
_GRAB = "anime"
_POST = "anime-done"
_TAGS = ["seadex"]


@dataclass(frozen=True)
class _Torrent:
    """A torrent as qBittorrent lists it, with the fields the service reads."""

    hash: str
    name: str
    added_on: object = 1_700_000_000
    """Epoch seconds. Typed loosely for the readings that are no time."""
    category: str = _GRAB
    total_size: int = 0
    state: str = "downloading"
    progress: float = 0.0

    @property
    def state_enum(self) -> qbittorrentapi.TorrentState:
        return qbittorrentapi.TorrentState(self.state)


@dataclass(frozen=True)
class _File:
    """A file as qBittorrent lists it in a torrent: its path inside the torrent, its size, and its priority."""

    name: str
    size: int
    priority: int = 1


@dataclass(frozen=True)
class _Add:
    """One add qBittorrent was asked for."""

    link: str
    category: str | None
    tags: list[str] | None


class _Qbit:
    """A fake of qBittorrent's client, holding `torrents`.

    Asked for a hash it answers that torrent. Asked for a category it lists the torrents in it, or raises
    `list_error`. A torrent's file list is `files[hash]`, raised when that is an error, and a torrent with none
    answers 404 as one that has left does. An add is kept in `added` and answered with `add_answer`, raised when
    that is an error. `listed_once_added` is a torrent qBittorrent lists as soon as it has taken an add.
    """

    def __init__(
        self,
        *,
        torrents: tuple[_Torrent, ...] = (),
        files: Mapping[str, list[_File] | Exception] | None = None,
        list_error: Exception | None = None,
        add_answer: str | TorrentsAddedMetadata | Exception = "Ok.",
        listed_once_added: _Torrent | None = None,
    ) -> None:
        self._torrents = {torrent.hash: torrent for torrent in torrents}
        self._files = files or {}
        self._list_error = list_error
        self._add_answer = add_answer
        self._listed_once_added = listed_once_added
        self.added: list[_Add] = []
        self.category_lists: list[str] = []
        self.files_reads: list[str] = []

    def torrents_info(self, *, torrent_hashes: str | None = None, category: str | None = None) -> list[_Torrent]:
        if category is not None:
            self.category_lists.append(category)
            if self._list_error is not None:
                raise self._list_error
            return [torrent for torrent in self._torrents.values() if torrent.category == category]
        return [torrent for torrent in self._torrents.values() if torrent.hash == torrent_hashes]

    def torrents_files(self, *, torrent_hash: str) -> list[_File]:
        self.files_reads.append(torrent_hash)
        files = self._files.get(torrent_hash, qbittorrentapi.NotFound404Error())
        if isinstance(files, Exception):
            raise files
        return files

    def torrents_add(self, *, urls: str, category: str | None, tags: list[str] | None) -> str | TorrentsAddedMetadata:
        self.added.append(_Add(urls, category, tags))
        if isinstance(self._add_answer, Exception):
            raise self._add_answer
        if self._listed_once_added is not None:
            self._torrents[self._listed_once_added.hash] = self._listed_once_added
        return self._add_answer


def _service(qbit: _Qbit | None, *, categories: ArrCategoryResolver | None = None) -> TorrentService:
    """The service over `qbit`, adding to `_GRAB` with `_TAGS`, its post-import category `_POST`.

    `categories` swaps in a resolver that reads the arr's download clients.
    """

    config = make_config(sonarr_torrent_category=_GRAB, sonarr_post_import_category=_POST)
    return TorrentService(
        # The SDK client has no interface to subclass, so the fake is cast where the service takes it.
        qbit=cast("qbittorrentapi.Client | None", qbit),
        web=httpx.Client(),
        categories=categories or make_categories(config),
        tags=_TAGS,
        logger=logging.getLogger("pearlarr.test"),
    )


def _release(tracker: Tracker = Tracker.NYAA, url: str = "https://nyaa.si/view/1") -> Release:
    """A release on `tracker` at `url`, under SeaDex's hash `_HASH`."""

    return make_release(url=url, tracker=tracker, infohash=_HASH)


_TOSHO_PAGE = "https://animetosho.org/view/cool-anime.1"
_TOSHO_TORRENT = "https://animetosho.org/storage/torrent/abc/cool-anime.torrent"
_RUTRACKER_TOPIC = "https://rutracker.org/forum/viewtopic.php?t=1"


class TestAddingARelease:
    """A release qBittorrent doesn't have is added by the link its tracker gives, under the grab category and tags."""

    @pytest.mark.parametrize(
        ("release", "tracker_answers", "link"),
        [
            pytest.param(
                _release(Tracker.NYAA, "https://nyaa.si/view/1"),
                {
                    "https://nyaa.si/download/1.torrent": httpx.Response(
                        200, headers=nyaa_disposition("Cool Anime.torrent")
                    )
                },
                "https://nyaa.si/download/1.torrent",
                id="nyaa-serves-the-torrent-file",
            ),
            pytest.param(
                _release(Tracker.ANIMETOSHO, _TOSHO_PAGE),
                {
                    _TOSHO_PAGE: httpx.Response(200, html='<h2 id="title">Cool Anime</h2>'),
                    ANIMETOSHO_FEED_URL: httpx.Response(
                        200, json=[{"link": _TOSHO_PAGE, "torrent_url": _TOSHO_TORRENT}]
                    ),
                },
                _TOSHO_TORRENT,
                id="animetoshos-feed-names-the-torrent-file",
            ),
            pytest.param(
                _release(Tracker.RUTRACKER, _RUTRACKER_TOPIC),
                {_RUTRACKER_TOPIC: httpx.Response(200, html='<h1 class="maintitle">Cool Anime</h1>')},
                f"magnet:?xt=urn%3Abtih%3A{_HASH}&tr=http%3A%2F%2Fbt2.t-ru.org%2Fann%3Fmagnet&dn=Cool+Anime",
                id="rutracker-gets-a-magnet-of-the-releases-hash",
            ),
        ],
    )
    @respx.mock
    def test_the_link_its_tracker_gives_goes_to_qbittorrent(
        self, release: Release, tracker_answers: Mapping[str, httpx.Response], link: str
    ) -> None:
        for url, answer in tracker_answers.items():
            respx.route(url=url).mock(return_value=answer)
        qbit = _Qbit()

        result = _service(qbit).add(item=release, dry_run=False)

        assert qbit.added == [_Add(link, category=_GRAB, tags=_TAGS)]
        # Named as its tracker names it, since qBittorrent doesn't list it yet.
        assert result == AddResult(AddStatus.ADDED, "Cool Anime")

    @respx.mock
    def test_an_add_qbittorrent_lists_at_once_goes_by_qbittorrents_name(self) -> None:
        # Nyaa names the torrent file for the release's page, and qBittorrent names the torrent by its own metadata.
        serve_named_nyaa_torrents({1: "[Group] Cool Anime (BD 1080p)"})
        qbit = _Qbit(listed_once_added=_Torrent(_HASH, "Cool Anime"))

        result = _service(qbit).add(item=_release(), dry_run=False)

        assert result.name == "Cool Anime"

    @respx.mock
    def test_qbittorrent_answering_with_counts_took_the_add(self) -> None:
        serve_nyaa_torrents(1)
        # qBittorrent 5.2's answer for a link to a torrent file it is still fetching. Older versions answer "Ok.".
        fetching = TorrentsAddedMetadata(
            {"added_torrent_ids": [], "failure_count": 0, "pending_count": 1, "success_count": 0}
        )

        result = _service(_Qbit(add_answer=fetching)).add(item=_release(), dry_run=False)

        assert result.outcome is AddStatus.ADDED

    @pytest.mark.parametrize(
        ("answer", "shown"),
        [
            pytest.param("Fails.", "Fails.", id="before-qbittorrent-5.2-the-answer-fails"),
            pytest.param(qbittorrentapi.Conflict409Error("Conflict"), "Conflict", id="from-qbittorrent-5.2-a-409"),
        ],
    )
    @respx.mock
    def test_an_add_qbittorrent_turns_down_fails_naming_the_release_and_the_answer(
        self, answer: str | qbittorrentapi.Conflict409Error, shown: str
    ) -> None:
        serve_nyaa_torrents(1)

        with pytest.raises(TorrentAddError) as raised:
            _service(_Qbit(add_answer=answer)).add(item=_release(), dry_run=False)

        assert str(raised.value) == (
            f"qBittorrent rejected the torrent from https://nyaa.si/view/1 (response: {shown!r})"
        )

    @respx.mock
    def test_a_release_animetoshos_feed_doesnt_list_fails_and_nothing_is_added(self) -> None:
        respx.get(_TOSHO_PAGE).respond(html='<h2 id="title">Cool Anime</h2>')
        respx.get(ANIMETOSHO_FEED_URL).respond(json=[])
        qbit = _Qbit()

        with pytest.raises(TrackerPageError) as raised:
            _service(qbit).add(item=_release(Tracker.ANIMETOSHO, _TOSHO_PAGE), dry_run=False)

        assert str(raised.value) == f"Could not extract a torrent download link from {_TOSHO_PAGE}"
        assert qbit.added == []


class TestAReleaseQbittorrentHas:
    """A release whose torrent qBittorrent holds is reported as that torrent, and nothing is added."""

    @pytest.mark.parametrize("dry_run", [pytest.param(False, id="a-run"), pytest.param(True, id="a-dry-run")])
    @respx.mock
    def test_it_is_found_by_its_hash_without_its_tracker(self, dry_run: bool) -> None:
        # Nyaa no longer serves the release, which only an add would need.
        nyaa_lacks_torrents(1)
        qbit = _Qbit(torrents=(_Torrent(_HASH, "Cool Anime"),))

        result = _service(qbit).add(item=_release(), dry_run=dry_run)

        assert (result.outcome, result.name) == (AddStatus.ALREADY_IN_QBIT, "Cool Anime")
        assert qbit.added == []

    @pytest.mark.parametrize(
        ("added_on", "expected"),
        [
            pytest.param(1_726_000_000, datetime.fromtimestamp(1_726_000_000), id="epoch-seconds"),
            pytest.param(1e30, None, id="too-big-to-be-a-time"),
            pytest.param(True, None, id="a-bool"),
            pytest.param(0, None, id="zero"),
            pytest.param("2026-01-01", None, id="a-string"),
        ],
    )
    def test_it_carries_the_time_qbittorrent_added_it(self, added_on: object, expected: datetime | None) -> None:
        """A reading that is no time is None, never an error."""

        qbit = _Qbit(torrents=(_Torrent(_HASH, "Cool Anime", added_on=added_on),))

        result = _service(qbit).add(item=_release(), dry_run=False)

        assert result.added_on == expected


_SEADEX = "b" * 40
_CROSS = "c" * 40
_OTHER = "d" * 40
_EPISODES = [_File("Show/Show - 01.mkv", 100), _File("Show/Show - 02.mkv", 200)]
"""The release's files as qBittorrent lists them inside a torrent's folder."""
_HELD_BY_CROSS: Mapping[str, list[_File] | Exception] = {_CROSS: _EPISODES}


def _seadex_release() -> Release:
    """SeaDex's release of `_EPISODES`, under its own hash."""

    return make_release(
        files=["Show - 01.mkv", "Show - 02.mkv"], size=[100, 200], tracker=Tracker.NYAA, infohash=_SEADEX
    )


def _holding(infohash: str, *, category: str = _GRAB, state: str = "downloading") -> _Torrent:
    """A torrent at `_EPISODES`'s total size, half done and downloading unless told otherwise."""

    return _Torrent(infohash, "Cross", category=category, total_size=300, state=state, progress=0.5)


def _seeding(infohash: str, *, category: str = _GRAB) -> _Torrent:
    """A torrent at `_EPISODES`'s total size that has finished and is seeding."""

    return _Torrent(infohash, "Cross", category=category, total_size=300, state="stalledUP", progress=1.0)


def _marked(service: TorrentService, item: Release, *, pearlarr_imports: bool = True) -> str | None:
    """Mark one title's dict holding `item` on a run Pearlarr imports for, and return the hash it was marked with."""

    service.bind_arr_run(pearlarr_imports=pearlarr_imports)
    service.mark_cross_seeds({"Group": GroupReleases(releases={item.url: item})})
    return item.cross_seed_hash


class TestMarkingCrossSeeds:
    """A release is marked with the hash of a torrent in the arr's categories that has exactly its files.

    Which torrents count depends on who imports them. When Pearlarr does, it's any torrent in the grab or the
    post-import category. When the arr does, it's an unfinished one in the grab category, the only kind the arr imports
    itself.
    """

    @pytest.mark.parametrize(
        ("torrent", "pearlarr_imports"),
        [
            pytest.param(_holding(_CROSS), True, id="downloading"),
            pytest.param(_holding(_CROSS), False, id="downloading-arr-imports"),
            pytest.param(_seeding(_CROSS, category=_POST), True, id="seeding-after-import"),
        ],
    )
    def test_a_torrent_that_counts_and_has_the_releases_files_marks_it(
        self, torrent: _Torrent, pearlarr_imports: bool
    ) -> None:
        qbit = _Qbit(torrents=(torrent,), files=_HELD_BY_CROSS)

        assert _marked(_service(qbit), _seadex_release(), pearlarr_imports=pearlarr_imports) == _CROSS

    @pytest.mark.parametrize(
        ("torrents", "files", "pearlarr_imports"),
        [
            pytest.param(
                (_holding(_CROSS),),
                {_CROSS: [_File("Show/Show - 01v2.mkv", 100), _EPISODES[1]]},
                True,
                id="a-name-differs",
            ),
            pytest.param(
                (_holding(_CROSS),),
                {_CROSS: [_EPISODES[0], replace(_EPISODES[1], priority=0)]},
                True,
                id="a-file-not-downloaded",
            ),
            pytest.param((_holding(_CROSS, category="tv"),), _HELD_BY_CROSS, True, id="in-another-category"),
            pytest.param((_holding(_CROSS, category=_POST),), _HELD_BY_CROSS, False, id="after-import-arr-imports"),
            pytest.param((_seeding(_CROSS),), _HELD_BY_CROSS, False, id="finished-arr-imports"),
            pytest.param((_holding(_CROSS, state="missingFiles"),), _HELD_BY_CROSS, True, id="errored"),
            pytest.param(
                (_holding(_CROSS), _holding(_SEADEX, category="tv")),
                _HELD_BY_CROSS,
                True,
                id="seadexs-own-in-another-category",
            ),
        ],
    )
    def test_a_release_no_torrent_that_counts_has_stays_seadexs(
        self, torrents: tuple[_Torrent, ...], files: Mapping[str, list[_File] | Exception], pearlarr_imports: bool
    ) -> None:
        """So does one whose own torrent is anywhere in qBittorrent."""

        qbit = _Qbit(torrents=torrents, files=files)

        assert _marked(_service(qbit), _seadex_release(), pearlarr_imports=pearlarr_imports) is None

    def test_a_run_with_no_qbittorrent_marks_nothing(self) -> None:
        # qBittorrent left out of the config makes every run a dry run, with no client to ask.
        assert _marked(_service(None), _seadex_release()) is None

    def test_each_release_of_each_group_is_checked(self) -> None:
        low = make_release(url="https://nyaa.si/view/2", files=["Show - 01 [720p].mkv"], size=[150])
        high = make_release(url="https://nyaa.si/view/3", files=["Show - 01 [1080p].mkv"], size=[250])
        held = _seadex_release()
        qbit = _Qbit(torrents=(_holding(_CROSS),), files=_HELD_BY_CROSS)

        _service(qbit).mark_cross_seeds(
            {
                "First": GroupReleases(releases={low.url: low}),
                "Second": GroupReleases(releases={high.url: high, held.url: held}),
            }
        )

        assert (low.cross_seed_hash, high.cross_seed_hash, held.cross_seed_hash) == (None, None, _CROSS)

    def test_the_oldest_of_two_torrents_with_the_files_marks_it(self) -> None:
        # Every run chooses the same one, though here the newer has finished.
        newer = replace(_seeding(_OTHER), added_on=1_700_000_500)
        qbit = _Qbit(torrents=(newer, _holding(_CROSS)), files={_CROSS: _EPISODES, _OTHER: _EPISODES})

        assert _marked(_service(qbit), _seadex_release()) == _CROSS

    def test_a_torrent_that_left_before_its_files_were_read_gives_way_to_the_next(self) -> None:
        qbit = _Qbit(torrents=(_holding(_CROSS), _holding(_OTHER)), files={_OTHER: _EPISODES})

        assert _marked(_service(qbit), _seadex_release()) == _OTHER

    @respx.mock
    def test_a_title_checked_while_the_arrs_clients_cant_be_read_is_left_and_the_next_title_looks(self) -> None:
        respx.get("http://arr.test/api/v3/downloadclient").side_effect = [
            httpx.Response(500),
            httpx.Response(200, json=[download_client_json(sonarr_client_fields(grab=_GRAB))]),
        ]
        qbit = _Qbit(torrents=(_holding(_CROSS),), files=_HELD_BY_CROSS)
        sources = CategorySources(replace(bind_arr_http()[0], retries=0), cast("qbittorrentapi.Client", qbit))
        service = _service(qbit, categories=ArrCategoryResolver(Arr.SONARR, ArrSettings(), sources))

        assert [_marked(service, _seadex_release()) for _ in range(2)] == [None, _CROSS]

    @pytest.mark.parametrize(
        ("list_error", "files"),
        [
            pytest.param(qbittorrentapi.APIConnectionError("Connection refused"), _HELD_BY_CROSS, id="listing"),
            pytest.param(None, {_CROSS: qbittorrentapi.APIConnectionError("Connection refused")}, id="a-file-list"),
        ],
    )
    def test_a_read_qbittorrent_fails_warns_once_and_the_runs_later_titles_go_unmarked(
        self, list_error: Exception | None, files: Mapping[str, list[_File] | Exception]
    ) -> None:
        recording = install_recording_hub()
        qbit = _Qbit(torrents=(_holding(_CROSS),), files=files, list_error=list_error)
        service = _service(qbit)

        marks = [_marked(service, _seadex_release()) for _ in range(2)]

        assert marks == [None, None]
        assert diagnostic_messages(recording, Severity.WARNING) == [
            (
                "Could not read qBittorrent's torrents (APIConnectionError) - "
                "this run may grab a release that another torrent already has"
            )
        ]

    def test_a_run_lists_each_category_once_and_reads_only_the_files_of_torrents_at_a_releases_size(self) -> None:
        # A category can hold thousands of torrents. The one listed first would be read first if its size didn't rule
        # it out.
        at_another_size = replace(_holding(_OTHER), total_size=999)
        qbit = _Qbit(torrents=(at_another_size, _holding(_CROSS)), files=_HELD_BY_CROSS)
        service = _service(qbit)

        marks = [_marked(service, _seadex_release()) for _ in range(2)]

        assert marks == [_CROSS, _CROSS]
        assert qbit.category_lists == [_GRAB, _POST]
        assert qbit.files_reads == [_CROSS]

    @pytest.mark.parametrize(
        ("arr", "wait_mode", "marked"),
        [
            pytest.param(Arr.SONARR, ImportWaitMode.BLOCKING, _CROSS, id="sonarr-that-waits"),
            pytest.param(Arr.SONARR, ImportWaitMode.OFF, None, id="sonarr-with-the-wait-off"),
            pytest.param(Arr.RADARR, ImportWaitMode.BLOCKING, None, id="radarr"),
        ],
    )
    def test_a_runs_releases_are_marked_as_pearlarr_importing_only_on_a_sonarr_run_that_waits(
        self, arr: Arr, wait_mode: ImportWaitMode, marked: str | None
    ) -> None:
        # The torrent has finished, so it counts only when Pearlarr imports.
        qbit = _Qbit(torrents=(_seeding(_CROSS),), files=_HELD_BY_CROSS)
        services = ArrRunServices(replace(make_run_deps(), torrents=_service(qbit)), arr)
        services.bind_arr_run(ArrRunState(arr=arr, import_wait_mode=wait_mode))
        listed = make_torrent_record(
            release_group="Group", file_names=("Show - 01.mkv", "Show - 02.mkv"), file_sizes=(100, 200)
        )

        seadex_dict = services.get_seadex_dict(make_entry_record(torrents=(listed,)))

        (item,) = seadex_dict["Group"].releases.values()
        assert item.cross_seed_hash == marked


class TestAddingAMarkedRelease:
    """A marked release's torrent is its cross-seed, and SeaDex's own is never added."""

    def test_it_is_found_as_its_cross_seed(self) -> None:
        qbit = _Qbit(torrents=(_Torrent(_CROSS, "Cross"),))

        result = _service(qbit).add(item=replace(_seadex_release(), cross_seed_hash=_CROSS), dry_run=False)

        assert (result.outcome, result.name) == (AddStatus.ALREADY_IN_QBIT, "Cross")
        assert qbit.added == []

    @respx.mock
    def test_its_cross_seed_having_left_fails_the_add(self) -> None:
        # Adding SeaDex's torrent here would put it under the cross-seed's pending import.
        serve_nyaa_torrents(1)
        qbit = _Qbit()

        with pytest.raises(TorrentAddError) as raised:
            _service(qbit).add(item=replace(_seadex_release(), cross_seed_hash=_CROSS), dry_run=False)

        assert str(raised.value) == "the torrent that has this release's files left qBittorrent during the run"
        assert qbit.added == []
