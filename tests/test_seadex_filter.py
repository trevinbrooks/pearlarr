# pyright: strict
"""Tests for the SeaDex release filter: the releases a title is offered from its SeaDex entry, and the pick among them.

A build leaves out the torrents on trackers not chosen and the ones with an ignored tag. Of the rest it keeps the
releases in the preferred audio and, among those, the ones SeaDex marks best. A private release is never grabbed. It
is offered all the same, so the plan can see whether the arr already has it, unless its group's public releases carry
its files. In fallback mode, a private release no preferred public release covers also brings the best public
releases not preferred.

What a title then shows, grabs and caches is `test_private_fallback.py`'s to prove, and the choice among groups on the
same files `test_grab_planner.py`'s.
"""

import io
import sys
from collections import Counter
from typing import TypedDict, Unpack

import pytest
from seadex import EntryRecord, Tag, TorrentRecord, Tracker

from pearlarr.arr_run_services import ArrRunServices
from pearlarr.config import Arr
from pearlarr.output import Severity
from pearlarr.releases import GroupReleases, Release, SeadexDict
from pearlarr.seadex_filter import SeadexReleaseFilter, file_size_cover

from .builders import make_config, make_entry_record, make_release_filter, make_run_deps, make_torrent_record
from .fakes import diagnostic_messages, install_recording_hub

AB_1 = "https://animebytes.tv/torrents.php?id=1"
AB_2 = "https://animebytes.tv/torrents.php?id=2"
NYAA_1 = "https://nyaa.si/view/1"
NYAA_2 = "https://nyaa.si/view/2"
NYAA_3 = "https://nyaa.si/view/3"
NYAA_4 = "https://nyaa.si/view/4"

type _Files = tuple[tuple[str, int], ...]
"""A torrent's files as SeaDex lists them, each a name and a size in bytes."""


def _files(*sizes: int) -> _Files:
    """One episode file of each size, for a torrent whose file names don't matter."""

    return tuple((f"Show - {number:02}.mkv", size) for number, size in enumerate(sizes, start=1))


def _torrent(group: str, url: str, files: _Files, *, tracker: Tracker, best: bool, dual: bool) -> TorrentRecord:
    """`tracker`'s torrent of `group`'s release. SeaDex gives a private tracker's torrent no hash."""

    return make_torrent_record(
        release_group=group,
        tracker=tracker,
        url=url,
        infohash="a" * 40 if tracker.is_public() else None,
        file_names=tuple(name for name, _ in files),
        file_sizes=tuple(size for _, size in files),
        is_best=best,
        is_dual_audio=dual,
    )


def _public(group: str, url: str, files: _Files, *, best: bool = True, dual: bool = False) -> TorrentRecord:
    """Nyaa's torrent of `group`'s release, which SeaDex marks best unless `best` says."""

    return _torrent(group, url, files, tracker=Tracker.NYAA, best=best, dual=dual)


def _private(group: str, url: str, files: _Files, *, best: bool = True, dual: bool = False) -> TorrentRecord:
    """AnimeBytes' torrent of `group`'s release, which SeaDex marks best unless `best` says."""

    return _torrent(group, url, files, tracker=Tracker.ANIMEBYTES, best=best, dual=dual)


_ALT = _public("Alt", NYAA_3, _files(55), best=False)
"""Alt's release on Nyaa, which SeaDex doesn't mark best."""


def _entry(*torrents: TorrentRecord) -> EntryRecord:
    """A SeaDex entry listing `torrents` in this order."""

    return make_entry_record(torrents=torrents)


class _Settings(TypedDict, total=False):
    """The SeaDex settings a filter test sets. Any it leaves out are `make_config`'s."""

    private_releases: str
    want_best: bool
    prefer_dual_audio: bool
    trackers: set[str]
    ignore_tags: list[str]


def _filter(**settings: Unpack[_Settings]) -> SeadexReleaseFilter:
    """A run's release filter under `settings`."""

    return make_release_filter(config=make_config(**settings))


def _links(offered: SeadexDict) -> dict[str, set[str]]:
    """The links of each group's releases."""

    return {group: set(group_releases.releases) for group, group_releases in offered.items()}


def _fallbacks(offered: SeadexDict) -> set[str]:
    """The links of the releases offered as public fallbacks."""

    return {url for group in offered.values() for url, release in group.releases.items() if release.is_fallback}


def _offered(entry: EntryRecord, *, private_releases: str = "fallback") -> dict[str, set[str]]:
    """The releases a build offers for `entry`, by group. The build is fallback mode's unless `private_releases` says."""

    return _links(_filter(private_releases=private_releases).build(entry))


class TestTheTorrentsABuildReads:
    """Each torrent SeaDex lists is a release of its group, but for those on a tracker not chosen or with an ignored tag."""

    def test_each_torrent_is_its_groups_release_with_what_seadex_lists_for_it(self) -> None:
        # Both releases are in the preferred audio. Raw's is on AnimeBytes alone, so nothing public covers it.
        tags = frozenset({Tag.DEBAND_RECOMMENDED})
        entry = _entry(
            make_torrent_record(
                release_group="Pick",
                tracker=Tracker.NYAA,
                url=NYAA_1,
                infohash="1" * 40,
                file_names=("Pick - 01.mkv", "Pick - 02.mkv"),
                file_sizes=(91, 92),
                is_dual_audio=True,
                tags=tags,
            ),
            make_torrent_record(
                release_group="Raw",
                tracker=Tracker.ANIMEBYTES,
                url=AB_1,
                infohash=None,
                file_names=("Raw - 01.mkv",),
                file_sizes=(81,),
                is_dual_audio=True,
            ),
        )

        assert _filter().build(entry) == {
            "Pick": GroupReleases(
                releases={
                    NYAA_1: Release(
                        url=NYAA_1,
                        files=["Pick - 01.mkv", "Pick - 02.mkv"],
                        file_sizes=[91, 92],
                        tracker=Tracker.NYAA,
                        is_public=True,
                        is_dual_audio=True,
                        infohash="1" * 40,
                    )
                },
                tags=tags,
            ),
            "Raw": GroupReleases(
                releases={
                    AB_1: Release(
                        url=AB_1,
                        files=["Raw - 01.mkv"],
                        file_sizes=[81],
                        tracker=Tracker.ANIMEBYTES,
                        is_public=False,
                        is_dual_audio=True,
                        infohash=None,
                    )
                }
            ),
        }

    def test_a_torrent_on_a_tracker_not_chosen_is_left_out_before_the_preferences_apply(self) -> None:
        # With AnimeBytes not chosen, Alt's release is all there is to prefer, though SeaDex doesn't mark it best.
        entry = _entry(_private("Pick", AB_1, _files(90)), _ALT)

        assert _links(_filter(trackers={"Nyaa"}).build(entry)) == {"Alt": {NYAA_3}}

    @pytest.mark.parametrize("ignored", ["Dolby Vision", "dolby vision"], ids=["as-seadex-spells-it", "in-lower-case"])
    def test_a_torrent_with_an_ignored_tag_is_left_out_before_the_preferences_apply(self, ignored: str) -> None:
        # The tagged release is the one SeaDex marks best.
        tagged = make_torrent_record(tags=frozenset({Tag.DOLBY_VISION}))

        assert _links(_filter(ignore_tags=[ignored]).build(_entry(tagged, _ALT))) == {"Alt": {NYAA_3}}


def _release(group: str, *, best: bool = False, dual: bool = False) -> TorrentRecord:
    """Nyaa's torrent of `group`'s release at a link of its own: single audio and not SeaDex's best unless marked."""

    return _public(group, f"https://nyaa.si/view/{group}", _files(90), best=best, dual=dual)


class TestThePreferredReleases:
    """The audio preference narrows the releases first, then SeaDex's best among what is left.

    Neither narrows to nothing: with no release in the preferred audio every release goes on, and so does every
    one left when none of them is best.
    """

    @pytest.mark.parametrize(
        ("settings", "listed", "preferred"),
        [
            pytest.param(
                _Settings(prefer_dual_audio=True, want_best=False),
                [_release("Dual", dual=True), _release("Single")],
                {"Dual"},
                id="dual-audio-when-preferred",
            ),
            pytest.param(
                _Settings(prefer_dual_audio=False, want_best=False),
                [_release("Dual", dual=True), _release("Single")],
                {"Single"},
                id="single-audio-when-not",
            ),
            pytest.param(
                _Settings(prefer_dual_audio=False, want_best=True),
                [_release("Best", best=True), _release("Rest")],
                {"Best"},
                id="the-best-when-wanted",
            ),
            pytest.param(
                _Settings(prefer_dual_audio=False, want_best=False),
                [_release("Best", best=True), _release("Rest")],
                {"Best", "Rest"},
                id="all-when-not",
            ),
            pytest.param(
                _Settings(prefer_dual_audio=False, want_best=True),
                [_release("One"), _release("Other")],
                {"One", "Other"},
                id="none-is-best",
            ),
            pytest.param(
                _Settings(prefer_dual_audio=True, want_best=True),
                [_release("Best", best=True), _release("Rest")],
                {"Best"},
                id="the-best-of-all-when-none-is-in-the-preferred-audio",
            ),
            pytest.param(
                _Settings(prefer_dual_audio=True, want_best=True),
                [_release("Best", best=True), _release("DualAlt", dual=True)],
                {"DualAlt"},
                id="a-dual-audio-alternative-over-a-single-audio-best",
            ),
            pytest.param(
                _Settings(prefer_dual_audio=False, want_best=True),
                [_release("DualBest", best=True, dual=True), _release("SingleAlt")],
                {"SingleAlt"},
                id="a-single-audio-alternative-over-a-dual-audio-best",
            ),
            pytest.param(
                _Settings(prefer_dual_audio=True, want_best=True),
                [
                    _release("DualBest", best=True, dual=True),
                    _release("DualAlt", dual=True),
                    _release("Best", best=True),
                ],
                {"DualBest"},
                id="the-best-of-the-preferred-audio",
            ),
        ],
    )
    def test_the_audio_preference_narrows_before_seadexs_best(
        self, settings: _Settings, listed: list[TorrentRecord], preferred: set[str]
    ) -> None:
        assert set(_filter(**settings).build(_entry(*listed))) == preferred


class TestAPrivateReleaseItsGroupsPublicReleasesCover:
    """Public releases cover a private one when they carry each of its file sizes as many times as it does.

    Names don't count: trackers lay the same files out differently, and SeaDex's own file names can differ between
    two torrents of one upload. A private release its group's public releases cover is dropped and brings no fallback.
    One not covered stays, and in fallback mode the best public releases not preferred are offered beside it, unless
    the preferred public releases of every group cover it between them.
    """

    @pytest.mark.parametrize(
        ("private", "public"),
        [
            pytest.param((("Pick - 01.mkv", 90),), (("Pick - 01.mkv", 90),), id="the-same-files"),
            pytest.param(
                (("NC/Pick NCED01.mkv", 70), ("Pick - 01.mkv", 90)),
                (("Pick NCED01.mkv", 70), ("Pick - 01.mkv", 90)),
                id="a-file-one-tracker-nests-in-a-folder",
            ),
            # Seen on SeaDex: a private torrent of one special, and the public batch it belongs to naming that file
            # as another special.
            pytest.param(
                (("Show S00E03.mkv", 1464436971),),
                (("Show S00E03.mkv", 938809391), ("Show S00E02.mkv", 1464436971)),
                id="files-seadex-names-differently",
            ),
        ],
    )
    def test_one_whose_file_sizes_its_groups_public_release_carries_is_dropped(
        self, private: _Files, public: _Files
    ) -> None:
        entry = _entry(_private("Pick", AB_1, private), _public("Pick", NYAA_1, public), _ALT)

        assert _offered(entry) == {"Pick": {NYAA_1}}

    def test_two_public_torrents_cover_it_between_them(self) -> None:
        # Pick's private batch carries both cours, and its public release is one torrent a cour.
        entry = _entry(
            _private("Pick", AB_1, (("S01/Pick - 01.mkv", 90), ("S02/Pick - 01.mkv", 95))),
            _public("Pick", NYAA_1, (("Pick - 01.mkv", 90),)),
            _public("Pick", NYAA_2, (("Pick - 01.mkv", 95),)),
            _ALT,
        )

        assert _offered(entry) == {"Pick": {NYAA_1, NYAA_2}}

    def test_it_is_dropped_in_warn_mode_too(self) -> None:
        entry = _entry(_private("Pick", AB_1, _files(90)), _public("Pick", NYAA_1, _files(90)))

        assert _offered(entry, private_releases="warn") == {"Pick": {NYAA_1}}

    @pytest.mark.parametrize(
        ("private", "public"),
        [
            pytest.param(
                (("Pick - 01.mkv", 90), ("Pick - 02.mkv", 95)),
                (("Pick - 01.mkv", 90),),
                id="a-file-the-public-one-lacks",
            ),
            # Another encode, or another version of the file: not the bytes the private torrent carries.
            pytest.param((("Pick - 01.mkv", 90),), (("Pick - 01.mkv", 91),), id="the-same-names-at-other-sizes"),
            # Two files of one size are two files, and the public torrent carries one.
            pytest.param(
                (("S01/Pick - 01.mkv", 90), ("S02/Pick - 01.mkv", 90)),
                (("Pick - 01.mkv", 90),),
                id="more-files-of-one-size",
            ),
        ],
    )
    def test_one_with_a_file_its_groups_public_release_lacks_stays_and_brings_a_fallback(
        self, private: _Files, public: _Files
    ) -> None:
        entry = _entry(_private("Pick", AB_1, private), _public("Pick", NYAA_1, public), _ALT)

        assert _offered(entry) == {"Pick": {AB_1, NYAA_1}, "Alt": {NYAA_3}}

    def test_one_covered_only_with_another_groups_public_release_stays_and_brings_no_fallback(self) -> None:
        # Seen on SeaDex: a private batch of its group's public release and one file another group published.
        entry = _entry(
            _private("Pick", AB_1, _files(90, 95)),
            _public("Pick", NYAA_1, _files(90)),
            _public("Patch", NYAA_2, (("Show - 02v2.mkv", 95),)),
            _ALT,
        )

        assert _offered(entry) == {"Pick": {AB_1, NYAA_1}, "Patch": {NYAA_2}}


def test_a_cover_counts_each_size_as_often_as_the_torrent_carrying_it_most() -> None:
    # Two torrents with one file of a size don't cover a torrent with two of it. One torrent with both does.
    assert file_size_cover([[100], [100, 200], [100, 100]]) == Counter({100: 2, 200: 1})


class TestFallbacks:
    """Fallback mode offers the best public releases not preferred beside a private release nothing preferred covers."""

    def test_a_private_release_nothing_preferred_covers_brings_the_public_release_not_preferred(self) -> None:
        entry = _entry(_private("Pick", AB_1, _files(90)), _ALT)

        offered = _filter(private_releases="fallback").build(entry)

        assert _links(offered) == {"Pick": {AB_1}, "Alt": {NYAA_3}}
        assert _fallbacks(offered) == {NYAA_3}

    def test_warn_mode_brings_none(self) -> None:
        entry = _entry(_private("Pick", AB_1, _files(90)), _ALT)

        assert _offered(entry, private_releases="warn") == {"Pick": {AB_1}}

    def test_its_own_groups_public_release_not_preferred_comes_back_as_the_fallback_and_covers_it(self) -> None:
        # Seen on SeaDex: the private torrent of a few specials is marked best, and the group's public batch, which
        # holds them too, is not.
        entry = _entry(
            _private("Pick", AB_1, (("Pick - S00E01.mkv", 70),)),
            _public("Pick", NYAA_1, (("Pick - S00E01.mkv", 70), ("Pick - S01E01.mkv", 90)), best=False),
        )

        offered = _filter(private_releases="fallback").build(entry)

        assert _links(offered) == {"Pick": {NYAA_1}}
        assert _fallbacks(offered) == {NYAA_1}

    def test_the_fallbacks_are_chosen_by_the_same_preferences(self) -> None:
        # AltSingle's release is SeaDex's best in its audio. AltDual's is in the preferred audio, which counts first.
        entry = _entry(
            _private("Pick", AB_1, _files(90), dual=True),
            _public("AltDual", NYAA_3, _files(55), best=False, dual=True),
            _public("AltSingle", NYAA_4, _files(44)),
        )

        assert _offered(entry) == {"Pick": {AB_1}, "AltDual": {NYAA_3}}

    def test_a_fallback_is_never_a_private_release(self) -> None:
        entry = _entry(_private("Pick", AB_1, _files(90)), _private("AltPrivate", AB_2, _files(66), best=False), _ALT)

        assert _offered(entry) == {"Pick": {AB_1}, "Alt": {NYAA_3}}

    @pytest.mark.parametrize(
        ("settings", "left_out"),
        [
            pytest.param(
                _Settings(private_releases="fallback", ignore_tags=["Broken"]),
                make_torrent_record(tags=frozenset({Tag.BROKEN})),
                id="with-an-ignored-tag",
            ),
            pytest.param(
                _Settings(private_releases="fallback", trackers={"AB", "Nyaa"}),
                make_torrent_record(tracker=Tracker.ANIMETOSHO),
                id="on-a-tracker-not-chosen",
            ),
        ],
    )
    def test_a_fallback_is_never_a_torrent_the_build_leaves_out(
        self, settings: _Settings, left_out: TorrentRecord
    ) -> None:
        entry = _entry(_private("Pick", AB_1, _files(90)), left_out)

        assert _links(_filter(**settings).build(entry)) == {"Pick": {AB_1}}


class TestATorrentSeaDexListsNoFilesFor:
    """A torrent listed without its files can't be compared by size, so its group decides.

    A private release with no files listed counts as covered by any preferred public release of its group. A
    preferred public release with no files listed counts as covering its group's private releases when fallbacks are
    looked for, though it drops none of them.
    """

    @pytest.mark.parametrize(
        "pick",
        [
            pytest.param((_private("Pick", AB_1, ()), _public("Pick", NYAA_1, _files(90))), id="listed-first"),
            pytest.param((_public("Pick", NYAA_1, _files(90)), _private("Pick", AB_1, ())), id="listed-last"),
        ],
    )
    def test_a_private_release_with_no_files_listed_is_dropped_beside_its_groups_public_release(
        self, pick: tuple[TorrentRecord, ...]
    ) -> None:
        assert _offered(_entry(*pick, _ALT)) == {"Pick": {NYAA_1}}

    def test_a_private_release_with_no_files_listed_and_no_public_release_of_its_group_brings_a_fallback(self) -> None:
        assert _offered(_entry(_private("Pick", AB_1, ()), _ALT)) == {"Pick": {AB_1}, "Alt": {NYAA_3}}

    @pytest.mark.parametrize(
        "pick",
        [
            pytest.param((_public("Pick", NYAA_1, ()), _private("Pick", AB_1, _files(90))), id="listed-first"),
            pytest.param((_private("Pick", AB_1, _files(90)), _public("Pick", NYAA_1, ())), id="listed-last"),
        ],
    )
    def test_a_public_release_with_no_files_listed_brings_its_groups_private_release_no_fallback(
        self, pick: tuple[TorrentRecord, ...]
    ) -> None:
        assert _offered(_entry(*pick, _ALT)) == {"Pick": {AB_1, NYAA_1}}


def _picked(entry: EntryRecord, **settings: Unpack[_Settings]) -> SeadexDict:
    """The releases a run under `settings` keeps of `entry`'s after it asks. The line on stdin is the answer."""

    run = ArrRunServices(make_run_deps(config=make_config(**settings)), Arr.SONARR)
    return run.filter_seadex_interactive(run.get_seadex_dict(sd_entry=entry), entry)


class TestThePick:
    """An interactive run asks which of a title's groups to grab, and a line typed at the prompt answers.

    The rows are printed, not logged, so they show at any log level.
    """

    THREE_GROUPS = _entry(
        _public("First", NYAA_1, _files(90)),
        _public("Second", NYAA_2, _files(80)),
        _public("Third", NYAA_3, _files(70)),
    )

    def test_it_shows_the_entrys_notes_and_numbers_the_groups_naming_the_fallbacks(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # The first note is wider than the 80 columns of a console that isn't a terminal, and stays one row.
        entry = make_entry_record(
            notes=(
                "Pick is JPN BD Encode+Commie (restyled dialogue, [anon]'s typesetting and karaoke, some song TLs)\n"
                "Alt is CR WEB-DL"
            ),
            torrents=(_private("Pick", AB_1, _files(90)), _ALT),
        )
        monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))

        _picked(entry, private_releases="fallback")

        assert capsys.readouterr().out == (
            "Multiple releases found - pick which to grab\n"
            "  SeaDex notes:\n"
            "  Pick is JPN BD Encode+Commie (restyled dialogue, [anon]'s typesetting and karaoke, some song TLs)\n"
            "  Alt is CR WEB-DL\n"
            "\n"
            "  [0]: Pick\n"
            "  [1]: Alt (public fallback)\n"
            "Which release group(s)? Enter one number, a comma-separated list, or leave blank for all: "
        )

    def test_a_group_with_a_fallback_beside_its_private_release_is_named_a_fallback(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Seen on SeaDex: Pick's public torrent isn't the best and lacks a file of its private one, so both are offered.
        entry = _entry(_private("Pick", AB_1, _files(90, 95)), _public("Pick", NYAA_1, _files(90), best=False), _ALT)
        monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))

        _picked(entry, private_releases="fallback")

        assert "  [0]: Pick (public fallback)\n" in capsys.readouterr().out

    def test_a_note_that_reads_as_broken_markup_is_shown_as_written(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # SeaDex's notes are free text, and "[/" starts a closing tag in rich's markup, which raises with none open.
        entry = make_entry_record(notes="[/Kaleido] mux is preferred", torrents=self.THREE_GROUPS.torrents)
        monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))

        _picked(entry)

        assert "  [/Kaleido] mux is preferred\n" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("answer", "kept"),
        [
            pytest.param("", {"First": {NYAA_1}, "Second": {NYAA_2}, "Third": {NYAA_3}}, id="a-blank-line-keeps-all"),
            pytest.param("1", {"Second": {NYAA_2}}, id="one-number"),
            pytest.param("0, 2", {"First": {NYAA_1}, "Third": {NYAA_3}}, id="a-comma-list-spaced-or-not"),
        ],
    )
    def test_an_answer_keeps_the_groups_it_numbers(
        self, answer: str, kept: dict[str, set[str]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "stdin", io.StringIO(f"{answer}\n"))

        assert _links(_picked(self.THREE_GROUPS)) == kept

    @pytest.mark.parametrize(
        ("answer", "kept", "warnings"),
        [
            pytest.param(
                "x",
                {},
                ["Skipping invalid selection 'x'", "No valid selection - grabbing nothing for this title"],
                id="not-a-number",
            ),
            pytest.param(
                "3",
                {},
                ["Skipping invalid selection '3'", "No valid selection - grabbing nothing for this title"],
                id="past-the-last-group",
            ),
            pytest.param("0,x", {"First": {NYAA_1}}, ["Skipping invalid selection 'x'"], id="beside-a-good-pick"),
        ],
    )
    def test_a_pick_that_numbers_no_group_is_skipped_with_a_warning(
        self, answer: str, kept: dict[str, set[str]], warnings: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recording = install_recording_hub()
        monkeypatch.setattr(sys, "stdin", io.StringIO(f"{answer}\n"))

        picked = _picked(self.THREE_GROUPS)

        assert _links(picked) == kept
        assert diagnostic_messages(recording, Severity.WARNING) == warnings
