# pyright: strict
"""Direct tests for the Sonarr and Radarr API models: how each reads its wire JSON, junk fields included."""

from datetime import date

import pytest

from pearlarr.arr_models import (
    AlternateTitle,
    CommandResource,
    DownloadClientRecord,
    HistoryPage,
    HistoryRecord,
    ManualImportCandidate,
    MatchedEpisode,
    ParsedFileInfo,
    QueueRecord,
    SeasonTypeCount,
    SonarrEpisode,
    SonarrHistoryRecord,
    SonarrSeries,
)
from pearlarr.releases import EpisodeKey


def test_sonarr_episode_reads_its_air_date_and_runtime() -> None:
    episode = SonarrEpisode.model_validate({"airDate": "2020-08-29", "runtime": 95})

    assert (episode.air_date, episode.runtime) == (date(2020, 8, 29), 95)


def test_sonarr_episode_reads_its_scene_numbers_and_a_missing_or_junk_one_as_none() -> None:
    numbered = SonarrEpisode.model_validate(
        {"sceneSeasonNumber": 2, "sceneEpisodeNumber": 5, "sceneAbsoluteEpisodeNumber": 17}
    )
    junk = SonarrEpisode.model_validate({"sceneSeasonNumber": None, "sceneEpisodeNumber": "five"})

    assert (numbered.scene_season_number, numbered.scene_episode_number, numbered.scene_absolute_episode_number) == (
        2,
        5,
        17,
    )
    assert (junk.scene_season_number, junk.scene_episode_number, junk.scene_absolute_episode_number) == (
        None,
        None,
        None,
    )


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"airDate": None, "runtime": None},
        {"airDate": "", "runtime": ""},
        {"airDate": "next summer", "runtime": "long"},
        {"airDate": 20200829, "runtime": [95]},
    ],
)
def test_sonarr_episode_reduces_a_missing_or_junk_air_date_and_runtime_to_none(raw: dict[str, object]) -> None:
    episode = SonarrEpisode.model_validate({"id": 7, **raw})

    assert episode == SonarrEpisode(id=7)


def test_a_renumbered_sonarr_episode_remembers_the_number_it_was_listed_under() -> None:
    row = SonarrEpisode.model_validate(
        {"id": 7, "seasonNumber": 1, "episodeNumber": 4, "absoluteEpisodeNumber": 4, "title": "Fourth", "tvdbId": 9001}
    )

    renumbered = row.renumbered(season=2, episode=1, absolute=None)

    assert (renumbered.season_number, renumbered.episode_number, renumbered.absolute_episode_number) == (2, 1, None)
    assert (renumbered.id, renumbered.title, renumbered.tvdb_id) == (7, "Fourth", 9001)
    assert (row.listed_as, renumbered.listed_as) == (None, EpisodeKey(1, 4))


def test_a_renumbered_sonarr_episode_keeps_everything_but_its_numbers() -> None:
    row = SonarrEpisode.model_validate(
        {
            "id": 7,
            "seasonNumber": 1,
            "episodeNumber": 4,
            "absoluteEpisodeNumber": 4,
            "title": "Fourth",
            "tvdbId": 9001,
            "airDate": "2020-08-29",
            "runtime": 24,
            "monitored": False,
            "episodeFileId": 3,
            "episodeFile": {"releaseGroup": "grp", "size": 5},
        }
    )

    renumbered = row.renumbered(season=2, episode=1, absolute=None)

    kept = row.model_copy(update={"season_number": 2, "episode_number": 1, "absolute_episode_number": None})
    assert renumbered.model_dump() == kept.model_dump()


def test_no_key_of_sonarrs_json_fills_the_number_an_episode_is_listed_under() -> None:
    episode = SonarrEpisode.model_validate(
        {"id": 7, "seasonNumber": 2, "episodeNumber": 1, "listed_as": [1, 4], "listedAs": [1, 4], "_listed_as": [1, 4]}
    )

    assert episode.listed_as is None


def test_command_resource_junk_file_entry_skips_without_dropping_the_command() -> None:
    """A junk `body.files[]` element is skipped while the command survives.

    A dropped command would blind the in-flight ManualImport guard.
    """

    command = CommandResource.model_validate(
        {
            "id": 7,
            "name": "ManualImport",
            "status": "started",
            "body": {"files": ["junk", {"downloadId": "ABC", "episodeIds": [1, "x", 2]}]},
        },
    )

    assert command.id == 7
    assert command.name == "ManualImport"
    [file] = command.files
    assert file.download_id == "ABC"
    assert file.episode_ids == (1, 2)


def test_sonarr_series_reads_its_orders_and_drops_a_junk_one_alone() -> None:
    """v4 sends no order fields. A null `seasonType` names no order, and a junk `seasonTypes[]` element drops alone."""

    assert SonarrSeries.model_validate({"id": 1, "title": "Show"}).seasonType == "official"
    assert SonarrSeries.model_validate({"id": 1, "title": "Show", "seasonType": None}).seasonType == ""

    series = SonarrSeries.model_validate(
        {
            "id": 1,
            "title": "Show",
            "seasonType": "dvd",
            "seasonTypes": [
                {"type": "official", "episodeCount": 4},
                {"type": "dvd"},
                {"type": "dvd", "episodeCount": 2},
            ],
        },
    )
    assert series.seasonType == "dvd"
    assert series.seasonTypes == (
        SeasonTypeCount(type="official", episode_count=4),
        SeasonTypeCount(type="dvd", episode_count=2),
    )


@pytest.mark.parametrize(
    ("raw", "sent"),
    [
        pytest.param({"id": 1, "title": "Show"}, False, id="no-key"),
        pytest.param({"id": 1, "title": "Show", "seasonType": "official"}, True, id="aired"),
        pytest.param({"id": 1, "title": "Show", "seasonType": "dvd"}, True, id="another-order"),
        pytest.param({"id": 1, "title": "Show", "seasonType": None}, True, id="null"),
    ],
)
def test_sonarr_series_knows_whether_its_order_was_sent(raw: dict[str, object], sent: bool) -> None:
    """A series with no `seasonType` key and one sent as `official` read as the same order, and only the key tells them apart."""

    assert SonarrSeries.model_validate(raw).order_sent is sent


@pytest.mark.parametrize(
    ("statistics", "count"),
    [
        pytest.param({"statistics": {"seasonCount": 1, "episodeCount": 12, "totalEpisodeCount": 13}}, 13, id="sent"),
        pytest.param({"statistics": {"seasonCount": 1, "episodeCount": 12}}, None, id="no-total"),
        pytest.param({"statistics": {"totalEpisodeCount": "many"}}, None, id="junk-total"),
        pytest.param({"statistics": None}, None, id="null-statistics"),
        pytest.param({}, None, id="no-statistics"),
    ],
)
def test_sonarr_series_reads_its_episode_count_off_its_statistics(
    statistics: dict[str, object], count: int | None
) -> None:
    series = SonarrSeries.model_validate({"id": 1, "title": "Show"} | statistics)

    assert series.totalEpisodeCount == count


def test_sonarr_series_reads_its_alternate_titles_and_drops_a_junk_one_alone() -> None:
    """A series with no `alternateTitles` has none, and a junk element (a null title among them) drops alone."""

    assert SonarrSeries.model_validate({"id": 1, "title": "Show"}).alternateTitles == ()

    series = SonarrSeries.model_validate(
        {
            "id": 1,
            "title": "Show",
            "alternateTitles": [
                {"title": "To Glimmer-Zu", "sceneSeasonNumber": -1},
                {"title": None, "sceneSeasonNumber": 2},
                "junk",
                {"title": "Shin To Glimmer-Zu", "sceneSeasonNumber": 2, "seasonNumber": 3, "sceneOrigin": "tvdb"},
            ],
        },
    )
    assert series.alternateTitles == (
        AlternateTitle(title="To Glimmer-Zu", scene_season_number=-1),
        AlternateTitle(title="Shin To Glimmer-Zu", scene_season_number=2, season_number=3, scene_origin="tvdb"),
    )


def test_an_alternate_title_with_junk_season_fields_keeps_its_name() -> None:
    raw = {"title": "To Glimmer-Zu", "sceneSeasonNumber": "two", "seasonNumber": None, "sceneOrigin": 7}

    assert AlternateTitle.model_validate(raw) == AlternateTitle(title="To Glimmer-Zu")


def test_an_alternate_title_reads_its_comment_and_a_null_one_as_blank() -> None:
    noted = AlternateTitle.model_validate({"title": "To Glimmer-Zu", "comment": "Limited matching"})

    assert noted.comment == "Limited matching"
    assert AlternateTitle.model_validate({"title": "To Glimmer-Zu", "comment": None}).comment == ""


def test_parsed_file_info_null_number_arrays_reduce_to_empty() -> None:
    """Sonarr nulls empty number arrays. They reduce to () like the absent case."""

    info = ParsedFileInfo.model_validate(
        {"parsedEpisodeInfo": {"seasonNumber": 1, "episodeNumbers": None, "absoluteEpisodeNumbers": None}},
    )
    assert info == ParsedFileInfo(season_number=1)


def test_parsed_file_info_reads_the_parsed_series_name_and_reduces_a_null_one() -> None:
    """The parsed series name comes along. A null one, or a null `parsedEpisodeInfo`, reads as "" and never fails."""

    lifted = ParsedFileInfo.model_validate({"parsedEpisodeInfo": {"seriesTitle": "To Glimmer-Zu"}})
    assert lifted.series_title == "To Glimmer-Zu"
    assert ParsedFileInfo.model_validate({"parsedEpisodeInfo": {"seriesTitle": None}}) == ParsedFileInfo()
    assert ParsedFileInfo.model_validate({"parsedEpisodeInfo": None, "episodes": []}) == ParsedFileInfo()


def test_parsed_file_info_reads_the_series_sonarr_matched_with_no_matched_episodes() -> None:
    assert ParsedFileInfo.model_validate({"series": {"id": 12, "title": "Show"}, "episodes": []}).series_id == 12


@pytest.mark.parametrize("series", [None, "junk", {"id": "junk"}, {"title": "Show"}])
def test_parsed_file_info_without_a_readable_series_id_names_no_series(series: object) -> None:
    assert ParsedFileInfo.model_validate({"series": series}) == ParsedFileInfo()


def test_parsed_file_info_with_numbers_replaces_only_the_numbers() -> None:
    """`with_numbers` swaps the episode numbers, absolute numbers, and matched pairs and keeps every other field."""

    info = ParsedFileInfo(
        season_number=1,
        episode_numbers=(5,),
        absolute_episode_numbers=(30,),
        matched_episodes=(MatchedEpisode(season_number=1, episode_number=5, id=105),),
        special=True,
        series_title="Show",
    )
    matched = (
        MatchedEpisode(season_number=1, episode_number=5, id=105),
        MatchedEpisode(season_number=1, episode_number=6),
    )

    assert info.with_numbers(episodes=(5, 6), absolutes=(), matched=matched) == ParsedFileInfo(
        season_number=1,
        episode_numbers=(5, 6),
        matched_episodes=matched,
        special=True,
        series_title="Show",
    )


def test_parsed_file_info_with_matched_replaces_only_the_matched_episodes() -> None:
    info = ParsedFileInfo(
        season_number=0,
        absolute_episode_numbers=(5,),
        matched_episodes=(MatchedEpisode(season_number=1, episode_number=5, id=15),),
        series_title="Show",
        series_id=1,
    )
    matched = (MatchedEpisode(season_number=2, episode_number=2, id=15),)

    assert info.with_matched(matched) == ParsedFileInfo(
        season_number=0,
        absolute_episode_numbers=(5,),
        matched_episodes=matched,
        series_title="Show",
        series_id=1,
    )


@pytest.mark.parametrize(
    ("rejections", "reasons"),
    [
        pytest.param(
            [{"reason": "Episode already imported", "type": "permanent"}],
            ["Episode already imported"],
            id="objects",
        ),
        pytest.param(["Sample file"], ["Sample file"], id="bare-text"),
        pytest.param([{"reason": None, "type": "permanent"}], [None], id="an-object-with-no-reason"),
        pytest.param(
            [42, {"reason": "Sample file"}, None, ["nested"]], ["Sample file"], id="anything-else-left-out-alone"
        ),
        pytest.param(None, [], id="null"),
    ],
)
def test_a_candidate_reads_each_rejections_reason(rejections: object, reasons: list[str | None]) -> None:
    candidate = ManualImportCandidate.model_validate({"rejections": rejections})

    assert [rejection.reason for rejection in candidate.rejections] == reasons


def test_a_queue_row_keeps_what_it_can_read_beside_the_fields_it_cant() -> None:
    row = QueueRecord.model_validate(
        {
            "seriesId": {"x": 1},
            "downloadId": 123,
            "trackedDownloadState": ["importing"],
            "trackedDownloadStatus": "warning",
        },
    )

    assert (row.series_id, row.download_id, row.state, row.status) == (0, None, None, "warning")


def test_history_record_field_name_construction_matches_alias_parse() -> None:
    """Field-name kwargs (the tests/fakes idiom) build the same record the aliased wire parse does.

    This is the `validate_by_name` contract.
    """

    by_name = HistoryRecord(id=2, date="d", item_id=5, event_type="grabbed", download_id="A")
    from_wire = HistoryRecord.model_validate(
        {"id": 2, "date": "d", "seriesId": 5, "eventType": "grabbed", "downloadId": "A"},
    )
    assert by_name == from_wire


@pytest.mark.parametrize(
    ("ids", "item_id"),
    [
        pytest.param({"seriesId": 7}, 7, id="sonarrs-series-id"),
        pytest.param({"movieId": 9}, 9, id="radarrs-movie-id"),
        pytest.param({}, 0, id="neither"),
        pytest.param({"seriesId": {"weird": True}}, 0, id="one-that-cant-be-read"),
    ],
)
def test_a_history_row_reads_its_item_id_under_either_arrs_key(ids: dict[str, object], item_id: int) -> None:
    """A row with no item id to read is kept with 0: the history checkpoint still moves past it, and it marks no title."""

    record = HistoryRecord.model_validate({"id": 21, "date": "d", "eventType": "grabbed", **ids})

    assert record == HistoryRecord(id=21, date="d", item_id=item_id, event_type="grabbed")


def test_sonarr_history_record_reads_the_import_row_fields() -> None:
    """`episodeId` and the `data` map's `droppedPath` land on the Sonarr row; the two-arr base carries neither."""

    row: dict[str, object] = {
        "id": 1,
        "eventType": "downloadFolderImported",
        "date": "d",
        "seriesId": 5,
        "episodeId": 77,
        "data": {"DroppedPath": "/d/a.mkv", "Reason": "x"},
    }
    record = SonarrHistoryRecord.model_validate(row)
    assert (record.item_id, record.episode_id, record.dropped_path, record.reason) == (5, 77, "/d/a.mkv", "x")
    # A top-level reason never blocks taking the path: each validator reads its own key.
    with_reason = SonarrHistoryRecord.model_validate({**row, "reason": "top"})
    assert (with_reason.reason, with_reason.dropped_path) == ("top", "/d/a.mkv")
    bare = SonarrHistoryRecord.model_validate({"eventType": "grabbed"})
    assert (bare.episode_id, bare.dropped_path) == (0, None)
    assert set(SonarrHistoryRecord.model_fields) - set(HistoryRecord.model_fields) == {"episode_id", "dropped_path"}
    assert "dropped_path" not in HistoryRecord.model_validate(row).model_dump()


def test_history_page_reads_total_records() -> None:
    """The envelope's `totalRecords` parses; an envelope without it reads as uncut."""

    assert HistoryPage.model_validate({"records": [], "totalRecords": 250}).total_records == 250
    assert HistoryPage.model_validate({"records": []}).total_records == 0


def test_download_client_reads_junk_as_disabled_and_last_and_drops_a_junk_field_alone() -> None:
    """A junk `enable` reads as disabled and a junk `priority` as the lowest, 50: a junk client never comes first.

    A junk `fields[]` element drops alone, and a category that isn't text is blank.
    """

    client = DownloadClientRecord.model_validate(
        {
            "enable": "false",
            "priority": "high",
            "fields": [
                "junk",
                {"name": "tvCategory", "value": "tv-sonarr"},
                {"name": "tvImportedCategory", "value": 7},
            ],
        },
    )

    assert client.enable is False
    assert client.priority == 50
    assert client.field_value("tvCategory") == "tv-sonarr"
    assert client.field_value("tvImportedCategory") is None
    assert DownloadClientRecord.model_validate({"enable": None}).enable is False
