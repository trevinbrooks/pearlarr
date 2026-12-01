# pyright: strict
"""What a Sonarr import posts for a file's quality and languages, read off the wire.

A real client and strategy sit between the JSON Sonarr answers and the command body it is sent. The posted file
always carries a quality, since Sonarr crashes naming a file imported without one: the definition for the file's
source and resolution, else the candidate's own as Sonarr sent it, else an explicit Unknown. Keys no model declares
go back as they came. How the source and resolution are chosen is `test_import_quality`'s to show, and which files
are posted for which episodes is `test_sonarr_import_payload`'s.
"""

import json
import logging

import pytest
import respx

from pearlarr.sonarr_client import SonarrClient
from pearlarr.wait_types import AttemptKind

from .builders import make_sonarr_sync, pending_import
from .fakes import bind_arr_http
from .http_mock import requests_sent

_URL = "http://sonarr.test"
_BASE = f"{_URL}/api/v3"
_PATH = "/d/Show - 01 [1080p].mkv"
_JAPANESE: dict[str, object] = {"id": 8, "name": "Japanese"}
_FIRST_REVISION: dict[str, object] = {"version": 1, "real": 0, "isRepack": False}
"""The revision of a file whose candidate names none."""
_UNKNOWN: dict[str, object] = {
    "quality": {"id": 0, "name": "Unknown", "source": "unknown", "resolution": 0},
    "revision": _FIRST_REVISION,
}


def _posted(
    candidate: dict[str, object],
    *,
    definitions: tuple[dict[str, object], ...] = (),
    languages: tuple[dict[str, object], ...] = (_JAPANESE,),
) -> object:
    """Import the pending import's one file, which Sonarr lists with `candidate`'s keys, and return the body posted."""

    # Around the import: nothing queued, the file's episode with no file yet, and a rescan that completes at once.
    respx.get(f"{_BASE}/queue").respond(json={"records": [], "totalRecords": 0})
    respx.get(f"{_BASE}/episode").respond(json=[{"id": 101, "seasonNumber": 1, "episodeNumber": 1, "episodeFileId": 0}])
    rescan = {"id": 55, "name": "RefreshMonitoredDownloads", "status": "completed"}
    respx.get(f"{_BASE}/command").respond(json=[rescan])
    respx.get(f"{_BASE}/command/55").respond(json=rescan)
    commands = respx.post(f"{_BASE}/command").respond(json={"id": 55})
    respx.get(f"{_BASE}/manualimport").respond(json=[{"path": _PATH, "rejections": [], **candidate}])
    respx.get(f"{_BASE}/qualitydefinition").respond(json=list(definitions))
    respx.get(f"{_BASE}/language").respond(json=list(languages))

    http, _hub = bind_arr_http(_URL)
    strategy = make_sonarr_sync(sonarr=SonarrClient(http=http, logger=logging.getLogger("pearlarr.test")))
    strategy.import_completed(pending_import(), "/d", AttemptKind.ORDINARY)

    # The rescan is posted first and the import last.
    body: object = json.loads(requests_sent(commands.calls)[-1].content)
    return body


def _import_of(*, quality: dict[str, object], languages: tuple[dict[str, object], ...] = (_JAPANESE,)) -> object:
    """The import command's body for the one file, with the quality and languages given."""

    return {
        "name": "ManualImport",
        "importMode": "auto",
        "files": [
            {
                "path": _PATH,
                "seriesId": 7,
                "episodeIds": [101],
                "releaseGroup": "SubGroup",
                # In upper case, as Sonarr keys its tracked downloads. An import under an id Sonarr doesn't match
                # leaves the queue record open, and Sonarr imports the download again.
                "downloadId": "ABC123",
                "languages": list(languages),
                "quality": quality,
            },
        ],
    }


@respx.mock
def test_a_quality_no_definition_matches_goes_back_as_sonarr_sent_it() -> None:
    # The candidate's own revision goes back with it, and so do the keys no model declares, inside the quality
    # and beside it.
    sent: dict[str, object] = {
        "quality": {"id": 7, "name": "Bluray-1080p", "source": "bluray", "resolution": 1080, "customInner": True},
        "revision": {"version": 2, "real": 0, "isRepack": True},
        "customOuter": [1, 2],
    }

    assert _posted({"quality": sent}) == _import_of(quality=sent)


@respx.mock
def test_a_quality_sonarr_defines_is_posted_as_the_definition_has_it() -> None:
    # The candidate names a source and a resolution. The definition with that pair gives the id and name Sonarr
    # knows the quality by, and its key no model declares goes along.
    defined: dict[str, object] = {
        "id": 3,
        "name": "WEBDL-1080p",
        "source": "web",
        "resolution": 1080,
        "modifier": "none",
    }

    posted = _posted(
        {"quality": {"quality": {"source": "web", "resolution": 1080}}}, definitions=({"quality": defined},)
    )

    assert posted == _import_of(quality={"quality": defined, "revision": _FIRST_REVISION})


@pytest.mark.parametrize(
    "candidate",
    [
        pytest.param({}, id="no-quality"),
        pytest.param({"quality": {}}, id="an-empty-quality"),
        pytest.param({"quality": {"quality": {}}}, id="a-quality-with-an-empty-inner-one"),
    ],
)
@respx.mock
def test_a_candidate_with_no_quality_to_read_is_posted_as_unknown(candidate: dict[str, object]) -> None:
    assert _posted(candidate) == _import_of(quality=_UNKNOWN)


@respx.mock
def test_a_language_sonarr_lists_with_no_id_is_posted_with_a_null_id() -> None:
    # A null has to reach Sonarr as a null, so the body keeps every key that was set, null or not.
    posted = _posted({}, languages=({"name": "Japanese"},))

    assert posted == _import_of(quality=_UNKNOWN, languages=({"id": None, "name": "Japanese"},))
