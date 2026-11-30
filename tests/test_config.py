# pyright: strict
"""Tests for the config file's settings: what a file loads as, what it refuses, and what the loaded config gives back.

They cover the starter copy a missing config gets, the config hash, loose file permissions, loading an older file,
the defaults that decide what a run does, blank and empty values, the keys and values a file may hold, qBittorrent's
login, the wait notification, each arr's connection, keeping secrets out of what is shown, and the selection hash.
How an older file's keys convert is in `test_config_migrations.py`, and environment overrides are in
`test_env_overrides.py`.
"""

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import pytest
import yaml
from pydantic import SecretStr, ValidationError
from seadex import Tracker

from pearlarr.boundary import Json
from pearlarr.config import (
    KNOWN_TRACKERS,
    PRIVATE_TRACKERS,
    PUBLIC_TRACKERS,
    AppConfig,
    Arr,
    ImportsSettings,
    PrivateReleaseAction,
    QbittorrentSettings,
    SeadexSettings,
    config_permissions_loose,
    redact_userinfo,
    secret_value,
    write_starter_config,
)
from pearlarr.config_migrations import CONFIG_VERSION
from pearlarr.wait_types import ImportWaitMode

from .builders import make_config

_DISCORD_WEBHOOK = "https://discord.com/api/webhooks/1234567890123456789/made-up-token"
_NTFY_WEBHOOK = "https://ntfy.sh/made-up-topic"


def _config_file(tmp_path: Path, text: str) -> Path:
    """`text` written as `config.yml`, byte for byte, so its newlines stay LF on every platform."""

    path = tmp_path / "config.yml"
    path.write_bytes(text.encode())
    return path


def _load(tmp_path: Path, text: str) -> AppConfig:
    return AppConfig.load(str(_config_file(tmp_path, text)))


class TestStarterCopy:
    """A missing config, like `config init`, gets the template as an owner-only starter copy to fill in."""

    def test_a_missing_config_gets_the_template_and_the_load_stops(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yml"
        with pytest.raises(FileNotFoundError, match="a template was written"):
            AppConfig.load(str(path))
        assert "sonarr" in yaml.safe_load(path.read_text(encoding="utf-8"))

    def test_the_starter_copy_drops_the_generated_banner(self, tmp_path: Path) -> None:
        # The copy is the user's to edit, not a generated file. The editor-schema line under the banner stays.
        path = tmp_path / "config.yml"
        write_starter_config(str(path))
        text = path.read_text(encoding="utf-8")
        assert "GENERATED" not in text
        assert "$schema=" in text

    @pytest.mark.skipif(os.name != "posix", reason="mode bits are POSIX-only")
    def test_the_starter_copy_is_owner_only(self, tmp_path: Path) -> None:
        # It will hold API keys, so it lands 0600 whatever the umask or the bundled template's mode.
        path = tmp_path / "config.yml"
        write_starter_config(str(path))
        assert (path.stat().st_mode & 0o777) == 0o600

    def test_the_starter_copy_loads_as_all_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yml"
        write_starter_config(str(path))
        assert AppConfig.load(str(path)).model_dump() == AppConfig().model_dump()


def test_the_config_hash_is_the_md5_of_the_file_bytes(tmp_path: Path) -> None:
    # The cache stores it. It hashes the bytes on disk, so migrating this version-less file in memory doesn't move it.
    text = "seadex:\n  private_releases: warn\n"
    assert _load(tmp_path, text).config_hash() == hashlib.md5(text.encode()).hexdigest()


class TestLoosePermissions:
    """A config anyone but its owner can read counts as loose, and the load warns about it."""

    @pytest.mark.skipif(os.name != "posix", reason="mode bits are POSIX-only")
    @pytest.mark.parametrize(
        ("mode", "loose"),
        [
            pytest.param(0o644, True, id="readable-by-everyone"),
            pytest.param(0o640, True, id="readable-by-its-group"),
            pytest.param(0o600, False, id="owner-only"),
        ],
    )
    def test_a_config_is_loose_when_anyone_but_its_owner_can_read_it(
        self,
        tmp_path: Path,
        mode: int,
        *,
        loose: bool,
    ) -> None:
        path = _config_file(tmp_path, "")
        path.chmod(mode)
        assert config_permissions_loose(str(path)) is loose

    def test_a_config_that_is_gone_is_not_loose(self, tmp_path: Path) -> None:
        # The load reports a missing file itself.
        assert config_permissions_loose(str(tmp_path / "config.yml")) is False


class TestOlderFiles:
    """A load brings an older file forward in memory and says what it changed, leaving the file as it was.

    How each older key and value converts is in `test_config_migrations.py`. A file from a newer Pearlarr, or with
    a version that isn't one, is refused by name.
    """

    def test_an_older_file_loads_with_its_removed_value_converted(self, tmp_path: Path) -> None:
        loaded = _load(tmp_path, "seadex:\n  private_releases: allow\n")
        assert loaded.seadex.private_releases is PrivateReleaseAction.WARN
        outcome = loaded.migration()
        assert outcome is not None
        assert outcome.from_version == 0
        assert (
            "seadex.private_releases 'allow' was removed - converted to 'warn' (private releases were never grabbed)"
            in outcome.notes
        )

    def test_a_current_file_loads_with_nothing_to_report(self, tmp_path: Path) -> None:
        assert _load(tmp_path, f"config_version: {CONFIG_VERSION}\n").migration() is None

    def test_a_blank_version_is_the_current_one(self, tmp_path: Path) -> None:
        # A blank key takes its default, so a blank version is current, not a file from before versioning.
        loaded = _load(tmp_path, "config_version:\n")
        assert loaded.config_version == CONFIG_VERSION
        assert loaded.migration() is None

    # Only a value an older Pearlarr took is converted. A file with no version may be a new hand-written one, so a
    # typo in it is refused like anywhere else.
    @pytest.mark.parametrize(
        ("text", "key"),
        [
            pytest.param(
                "advanced:\n  log_level: WARNIN\n",  # codespell:ignore warnin
                "log_level",
                id="misspelled-log-level",
            ),
            # `mode` is import_mode's older name: the load renames it, and the value is refused under the new name.
            pytest.param(
                "imports:\n  mode: hardlink\n", "import_mode", id="older-key-name-with-a-value-that-never-was"
            ),
        ],
    )
    def test_a_value_that_was_never_valid_is_refused_in_a_file_with_no_version(
        self,
        tmp_path: Path,
        text: str,
        key: str,
    ) -> None:
        with pytest.raises(ValidationError, match=key):
            _load(tmp_path, text)

    def test_a_file_from_a_newer_pearlarr_is_refused_naming_both_versions(self, tmp_path: Path) -> None:
        newer = CONFIG_VERSION + 1
        with pytest.raises(ValidationError, match=f"schema version {newer}; this version reads up to {CONFIG_VERSION}"):
            _load(tmp_path, f"config_version: {newer}\n")

    @pytest.mark.parametrize("version", [pytest.param("banana", id="a-word"), pytest.param("-3", id="negative")])
    def test_a_version_that_is_not_one_is_refused_by_name(self, tmp_path: Path, version: str) -> None:
        with pytest.raises(ValidationError, match="config_version"):
            _load(tmp_path, f"config_version: {version}\n")

    def test_loading_an_older_file_leaves_it_as_it_was(self, tmp_path: Path) -> None:
        text = "seadex:\n  private_releases: allow\n"
        path = _config_file(tmp_path, text)
        AppConfig.load(str(path))
        assert path.read_bytes() == text.encode()

    def test_version_zero_is_refused_when_nothing_migrates_it(self) -> None:
        # A load migrates a version 0 file before validating it, so only a mapping validated without a load meets this.
        with pytest.raises(ValidationError, match="config_version"):
            AppConfig.model_validate({"config_version": 0})


class TestDefaults:
    """What a run does when the file says nothing.

    The generated docs list the same defaults, but they are regenerated from the code, so they follow a wrong one.
    """

    @pytest.mark.parametrize(
        ("group", "key", "default"),
        [
            # An older file's public_only is dropped with "behavior unchanged" because warn is what it did.
            pytest.param("seadex", "private_releases", PrivateReleaseAction.WARN, id="private-only-titles-warn"),
            pytest.param("seadex", "prefer_dual_audio", True, id="dual-audio-is-preferred"),
            pytest.param("seadex", "want_best", True, id="seadex-best-is-preferred"),
            pytest.param("seadex", "ignore_tags", [], id="no-release-tag-is-skipped"),
            pytest.param("seadex", "ignore_anilist_ids", set[int](), id="no-title-is-ignored"),
            pytest.param("seadex", "ignore_seadex_update_times", False, id="unchanged-seadex-entries-are-skipped"),
            pytest.param("sonarr", "verify_ssl", True, id="certificates-are-verified"),
            # Left out, the arr's own client category is adopted, which an older file's migration notes.
            pytest.param("sonarr", "torrent_category", None, id="the-arrs-own-category-is-adopted"),
            pytest.param("qbittorrent", "tags", None, id="torrents-get-no-tags"),
            pytest.param("qbittorrent", "options", {}, id="no-extra-client-options"),
            # An older file's migration notes that the wait pass now waits by default.
            pytest.param("imports", "wait_mode", ImportWaitMode.BLOCKING, id="the-wait-pass-waits"),
            pytest.param("imports", "download_timeout", 3600, id="an-hour-to-download"),
            pytest.param("imports", "import_timeout", 600, id="ten-minutes-to-import"),
            pytest.param("imports", "poll_interval", 30, id="a-poll-every-thirty-seconds"),
            pytest.param("imports", "progress_poll_interval", 5, id="a-progress-poll-every-five-seconds"),
            pytest.param("imports", "progress_line_interval", 300, id="a-progress-line-every-five-minutes"),
            pytest.param("imports", "import_mode", "auto", id="sonarr-chooses-move-or-copy"),
            pytest.param("imports", "default_quality", None, id="no-default-quality"),
            pytest.param("imports", "remove_from_queue", True, id="leftover-queue-records-are-removed"),
            pytest.param("notifications", "discord_url", None, id="no-discord-webhook"),
            pytest.param("schedule", "interval_hours", 6.0, id="a-run-every-six-hours"),
            pytest.param("advanced", "sleep_time", 0, id="no-sleep-between-queries"),
            pytest.param("advanced", "interactive", False, id="releases-are-chosen-without-asking"),
            pytest.param("advanced", "max_torrents_to_add", 10, id="a-run-adds-ten-torrents-at-most"),
            pytest.param("advanced", "detect_arr_activity", True, id="titles-the-arr-changed-are-checked-again"),
            pytest.param("advanced", "log_level", "INFO", id="info-and-above-is-logged"),
            pytest.param("advanced", "log_format", "auto", id="the-log-format-follows-the-terminal"),
            pytest.param("mappings", "refresh_days", 1, id="mappings-are-downloaded-daily"),
            pytest.param("mappings", "anime_ids", None, id="the-anime-ids-source-is-downloaded"),
        ],
    )
    def test_a_setting_left_out_takes_its_default(self, group: str, key: str, default: Json | set[int]) -> None:
        assert AppConfig().model_dump()[group][key] == default


class TestBlankValues:
    """A blank value takes its default, the same as leaving the key out.

    An empty language list takes its default too, so a file is never imported with no language.
    """

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param({"imports": {"download_timeout": None}}, id="a-number"),
            pytest.param({"imports": {"import_mode": None}}, id="a-choice"),
            pytest.param({"seadex": {"ignore_tags": None}}, id="a-list"),
            pytest.param({"seadex": {"ignore_anilist_ids": None}}, id="a-set"),
            pytest.param({"seadex": None}, id="a-whole-group"),
        ],
    )
    def test_a_blank_value_takes_its_default(self, raw: dict[str, Json]) -> None:
        assert AppConfig.model_validate(raw) == AppConfig()

    @pytest.mark.parametrize(
        ("key", "default"),
        [
            pytest.param("languages_dual", ["Japanese", "English"], id="dual-audio"),
            pytest.param("languages_single", ["Japanese"], id="single-audio"),
        ],
    )
    def test_an_empty_language_list_takes_its_default(self, key: str, default: list[str]) -> None:
        # Sonarr reads a file with no language as Unknown and may grab it again.
        assert ImportsSettings.model_validate({key: []}).model_dump()[key] == default


class TestUnknownKeys:
    """A key Pearlarr doesn't know is refused by name, blank or not, so a typo is never silently ignored."""

    @pytest.mark.parametrize(
        ("raw", "key"),
        [
            pytest.param({"seadex": {"want_bset": False}}, "want_bset", id="misspelled-key"),
            pytest.param({"seadex": {"want_bset": None}}, "want_bset", id="misspelled-key-left-blank"),
            pytest.param({"sonar": {"url": "http://localhost:8989"}}, "sonar", id="misspelled-group"),
            # A removed key converts only in a file from before its removal.
            pytest.param({"seadex": {"public_only": True}}, "public_only", id="removed-key-in-a-current-file"),
        ],
    )
    def test_an_unknown_key_is_refused_by_name(self, raw: dict[str, Json], key: str) -> None:
        with pytest.raises(ValidationError, match=key):
            AppConfig.model_validate(raw)


class TestChoices:
    """A setting with a set list of values takes the documented ones and refuses any other by name.

    The log level and format are read in any case.
    """

    @pytest.mark.parametrize(
        ("group", "key", "written", "read"),
        [
            pytest.param("seadex", "private_releases", "warn", PrivateReleaseAction.WARN, id="private_releases-warn"),
            pytest.param(
                "seadex",
                "private_releases",
                "fallback",
                PrivateReleaseAction.FALLBACK,
                id="private_releases-fallback",
            ),
            pytest.param("imports", "wait_mode", "deferred", ImportWaitMode.DEFERRED, id="wait_mode-deferred"),
            pytest.param("imports", "wait_mode", "blocking", ImportWaitMode.BLOCKING, id="wait_mode-blocking"),
            pytest.param("imports", "wait_mode", "off", ImportWaitMode.OFF, id="wait_mode-off"),
            pytest.param("imports", "import_mode", "move", "move", id="import_mode-move"),
            pytest.param("imports", "import_mode", "copy", "copy", id="import_mode-copy"),
            pytest.param("advanced", "log_level", "debug", "DEBUG", id="log_level-debug"),
            pytest.param("advanced", "log_level", "error", "ERROR", id="log_level-error"),
            pytest.param("advanced", "log_format", "JSON", "json", id="log_format-json"),
        ],
    )
    def test_a_documented_value_is_taken(self, group: str, key: str, written: str, read: str) -> None:
        assert AppConfig.model_validate({group: {key: written}}).model_dump()[group][key] == read

    @pytest.mark.parametrize(
        ("group", "key", "written"),
        [
            pytest.param("seadex", "private_releases", "skip", id="private_releases"),
            pytest.param("imports", "wait_mode", "wait", id="wait_mode"),
            pytest.param("imports", "import_mode", "hardlink", id="import_mode"),
            pytest.param("advanced", "log_level", "VERBOSE", id="log_level"),
            pytest.param("advanced", "log_format", "text", id="log_format"),
        ],
    )
    def test_any_other_value_is_refused_by_name(self, group: str, key: str, written: str) -> None:
        with pytest.raises(ValidationError, match=key):
            AppConfig.model_validate({group: {key: written}})

    def test_an_unquoted_off_for_wait_mode_reads_as_off(self) -> None:
        # YAML reads a bare off, the documented way to turn the wait pass off, as false.
        parsed = yaml.safe_load("wait_mode: off")
        assert parsed == {"wait_mode": False}
        assert ImportsSettings.model_validate(parsed).wait_mode is ImportWaitMode.OFF


@dataclass(frozen=True)
class _Floor:
    """A number setting's floor: the lowest value it takes, and the value below it that it refuses."""

    group: str
    key: str
    taken: float
    refused: float


_FLOORS = [
    # Hours must be above 0, so the row takes half an hour.
    pytest.param(_Floor("schedule", "interval_hours", 0.5, 0), id="schedule.interval_hours"),
    pytest.param(_Floor("imports", "download_timeout", 1, 0), id="imports.download_timeout"),
    pytest.param(_Floor("imports", "import_timeout", 1, 0), id="imports.import_timeout"),
    pytest.param(_Floor("imports", "poll_interval", 1, 0), id="imports.poll_interval"),
    pytest.param(_Floor("imports", "progress_poll_interval", 0, -1), id="imports.progress_poll_interval"),
    pytest.param(_Floor("imports", "progress_line_interval", 1, 0), id="imports.progress_line_interval"),
    pytest.param(_Floor("advanced", "sleep_time", 0, -1), id="advanced.sleep_time"),
    pytest.param(_Floor("advanced", "max_torrents_to_add", 0, -1), id="advanced.max_torrents_to_add"),
    pytest.param(_Floor("advanced", "log_retention_days", 1, 0), id="advanced.log_retention_days"),
    pytest.param(_Floor("mappings", "refresh_days", 0, -1), id="mappings.refresh_days"),
]


class TestNumberFloors:
    """Each number setting has a floor, and a value below it is refused by name.

    Where 0 is taken it means something: no sleep between queries, no cap on torrents added, mappings downloaded
    every run, no extra wait-screen refreshes. Every other setting refuses 0.
    """

    @pytest.mark.parametrize("floor", _FLOORS)
    def test_the_floor_is_taken(self, floor: _Floor) -> None:
        loaded = AppConfig.model_validate({floor.group: {floor.key: floor.taken}})
        assert loaded.model_dump()[floor.group][floor.key] == floor.taken

    @pytest.mark.parametrize("floor", _FLOORS)
    def test_a_value_below_the_floor_is_refused_by_name(self, floor: _Floor) -> None:
        with pytest.raises(ValidationError, match=floor.key):
            AppConfig.model_validate({floor.group: {floor.key: floor.refused}})

    # YAML reads .inf and .nan as these.
    @pytest.mark.parametrize("hours", [pytest.param(float("inf"), id="infinity"), pytest.param(float("nan"), id="nan")])
    def test_an_endless_or_undefined_schedule_interval_is_refused(self, hours: float) -> None:
        with pytest.raises(ValidationError, match="interval_hours"):
            AppConfig.model_validate({"schedule": {"interval_hours": hours}})


class TestTrackers:
    """`seadex.trackers` reads names in any case, one name or a list. Empty or left out means every named tracker."""

    def test_left_out_it_is_every_public_and_private_tracker(self) -> None:
        # Private releases are never grabbed, but they are left out only after the check against what the arr
        # already has, so the default keeps them.
        assert SeadexSettings().trackers == PUBLIC_TRACKERS | PRIVATE_TRACKERS

    def test_names_are_read_in_any_case(self) -> None:
        assert SeadexSettings.model_validate({"trackers": ["Nyaa", "AB"]}).trackers == {"nyaa", "ab"}

    def test_a_single_name_is_one_tracker(self) -> None:
        # Not split into letters that match nothing.
        assert SeadexSettings.model_validate({"trackers": "Nyaa"}).trackers == {"nyaa"}

    @pytest.mark.parametrize("empty", [pytest.param([], id="list"), pytest.param("", id="string")])
    def test_an_empty_value_is_every_public_and_private_tracker(self, empty: list[str] | str) -> None:
        # Empty means no restriction, never a run that grabs nothing.
        assert SeadexSettings.model_validate({"trackers": empty}).trackers == PUBLIC_TRACKERS | PRIVATE_TRACKERS

    def test_a_number_is_refused_by_name(self) -> None:
        with pytest.raises(ValidationError, match="trackers"):
            SeadexSettings.model_validate({"trackers": 5})

    def test_the_known_names_are_the_installed_seadex_trackers(self) -> None:
        # The names are spelled out in config.py, which stays clear of seadex so boot stays light.
        assert {tracker.value.casefold() for tracker in Tracker} == KNOWN_TRACKERS


def test_quoted_anilist_ids_are_read_as_numbers() -> None:
    # A title is matched by its id as a number, so a quoted id still ignores it.
    loaded = SeadexSettings.model_validate({"ignore_anilist_ids": ["154587", 21]})
    assert loaded.ignore_anilist_ids == {154587, 21}


class TestMappingSources:
    """A mapping source takes false to switch it off. True is refused: a blank source is already downloaded."""

    @pytest.mark.parametrize("source", ["anibridge", "anime_ids", "anime_lists"])
    def test_true_is_refused_by_name(self, source: str) -> None:
        with pytest.raises(ValidationError, match=source):
            AppConfig.model_validate({"mappings": {source: True}})

    def test_false_is_taken(self) -> None:
        assert AppConfig.model_validate({"mappings": {"anime_ids": False}}).mappings.anime_ids is False


class TestQbittorrent:
    """`credentials()` gives the login only with the host, username and password all set. Without it runs are dry."""

    def test_a_full_login_is_given_with_the_password_unmasked(self) -> None:
        login = {"host": "http://localhost:8080", "username": "pearlarr", "password": "hunter2"}
        assert QbittorrentSettings.model_validate(login).credentials() == (
            "http://localhost:8080",
            "pearlarr",
            "hunter2",
        )

    @pytest.mark.parametrize(
        "login",
        [
            pytest.param({"username": "pearlarr", "password": "hunter2"}, id="no-host"),
            pytest.param({"host": "http://localhost:8080", "password": "hunter2"}, id="no-username"),
            pytest.param({"host": "http://localhost:8080", "username": "pearlarr"}, id="no-password"),
            pytest.param(
                {"host": "http://localhost:8080", "username": "pearlarr", "password": ""}, id="empty-password"
            ),
        ],
    )
    def test_a_login_with_a_part_missing_is_none(self, login: dict[str, str]) -> None:
        assert QbittorrentSettings.model_validate(login).credentials() is None

    def test_options_are_passed_on_as_written(self) -> None:
        # They go to the qbittorrent-api client as keyword arguments, so their case stays.
        settings = QbittorrentSettings.model_validate({"options": {"VERIFY_WEBUI_CERTIFICATE": False}})
        assert settings.options == {"VERIFY_WEBUI_CERTIFICATE": False}


class TestWaitNotify:
    """Left out, `wait_notify` is on whenever a webhook is set. A value written in the file wins."""

    @pytest.mark.parametrize(
        ("webhooks", "wait_notify"),
        [
            pytest.param({}, False, id="no-webhook"),
            pytest.param({"discord_url": _DISCORD_WEBHOOK}, True, id="discord"),
            pytest.param({"wait_webhook_url": _NTFY_WEBHOOK}, True, id="wait-webhook"),
        ],
    )
    def test_left_out_it_follows_the_webhooks(self, webhooks: dict[str, str], *, wait_notify: bool) -> None:
        assert AppConfig.model_validate({"notifications": webhooks}).notifications.wait_notify is wait_notify

    def test_a_written_value_wins_over_a_webhook(self) -> None:
        notifications = {"discord_url": _DISCORD_WEBHOOK, "wait_notify": False}
        assert AppConfig.model_validate({"notifications": notifications}).notifications.wait_notify is False


class TestConnection:
    """Each arr reads its own group, and its connection is the url and api key both set."""

    def test_each_arr_reads_its_own_group(self) -> None:
        loaded = AppConfig.model_validate(
            {"sonarr": {"torrent_category": "anime-tv"}, "radarr": {"torrent_category": "anime-movies"}},
        )
        assert loaded.for_arr(Arr.SONARR).torrent_category == "anime-tv"
        assert loaded.for_arr(Arr.RADARR).torrent_category == "anime-movies"

    def test_a_configured_arr_gives_its_url_and_api_key_unmasked(self) -> None:
        loaded = AppConfig.model_validate({"sonarr": {"url": "http://localhost:8989", "api_key": "5f2a9c0e7b1d"}})
        assert loaded.require_connection(Arr.SONARR) == ("http://localhost:8989", "5f2a9c0e7b1d")

    def test_an_arr_with_no_url_is_refused_by_name(self) -> None:
        with pytest.raises(ValueError, match=r"sonarr\.url"):
            AppConfig().require_connection(Arr.SONARR)

    def test_an_empty_api_key_leaves_the_arr_half_configured(self) -> None:
        # A quoted empty key reads as unset, like a blank one.
        loaded = AppConfig.model_validate({"sonarr": {"url": "http://localhost:8989", "api_key": ""}})
        assert loaded.missing_arr_keys(Arr.SONARR) == ("sonarr.api_key",)


def _json_dump(config: AppConfig) -> str:
    return str(config.model_dump(mode="json"))


class TestSecrets:
    """The api keys, the qBittorrent password and the webhook URLs are masked everywhere but where they are used."""

    _RAW: ClassVar[dict[str, Json]] = {
        "sonarr": {"api_key": "5f2a9c0e7b1d"},
        "radarr": {"api_key": "a7c1e3f5b9d2"},
        "qbittorrent": {"password": "hunter2"},
        "notifications": {"discord_url": _DISCORD_WEBHOOK, "wait_webhook_url": _NTFY_WEBHOOK},
    }
    _SECRETS = ("5f2a9c0e7b1d", "a7c1e3f5b9d2", "hunter2", "made-up-token", "made-up-topic")

    # A config logged in a traceback or dumped into a bug report.
    @pytest.mark.parametrize(
        "render",
        [
            pytest.param(repr, id="repr"),
            pytest.param(str, id="str"),
            pytest.param(_json_dump, id="json-dump"),
        ],
    )
    def test_the_config_shown_as_text_holds_no_secret(self, render: Callable[[AppConfig], str]) -> None:
        shown = render(AppConfig.model_validate(self._RAW))
        assert [secret for secret in self._SECRETS if secret in shown] == []

    def test_a_refused_value_is_not_shown_in_the_error(self) -> None:
        # A credential pasted under the wrong key.
        with pytest.raises(ValidationError) as excinfo:
            AppConfig.model_validate({"advanced": {"sleep_time": "hunter2"}})
        assert "hunter2" not in str(excinfo.value)

    def test_secret_value_unmasks_a_secret_and_passes_none_on(self) -> None:
        assert secret_value(SecretStr(_DISCORD_WEBHOOK)) == _DISCORD_WEBHOOK
        assert secret_value(None) is None

    def test_a_url_login_is_masked_whole_when_its_password_holds_an_at_sign(self) -> None:
        masked = redact_userinfo("http://pearlarr:p@ssword@localhost:8989/sonarr")
        assert masked == "http://REDACTED@localhost:8989/sonarr"


class TestSelectionHash:
    """The selection hash moves when a setting that picks releases changes, and with nothing else."""

    @pytest.mark.parametrize(
        ("setting", "value"),
        [
            pytest.param("want_best", False, id="want_best"),
            pytest.param("private_releases", "fallback", id="private_releases"),
            pytest.param("trackers", ["nyaa"], id="trackers"),
            pytest.param("ignore_anilist_ids", [154587], id="ignore_anilist_ids"),
            pytest.param("ignore_tags", ["Dolby Vision"], id="ignore_tags"),
            pytest.param("import_languages_dual", ["English"], id="languages_dual"),
            pytest.param("import_languages_single", ["English"], id="languages_single"),
        ],
    )
    def test_a_selection_setting_moves_the_hash(self, setting: str, value: Json) -> None:
        assert make_config(**{setting: value}).selection_hash() != make_config().selection_hash()

    def test_a_new_selection_rules_version_moves_the_hash(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A rule change in the code checks cached titles again, like a settings change. The rules version is a
        # constant in the code, so patching it is the only way to see a new one.
        before = make_config().selection_hash()
        monkeypatch.setattr("pearlarr.config.SELECTION_RULES_VERSION", 999)
        assert make_config().selection_hash() != before

    @pytest.mark.parametrize(
        ("setting", "value"),
        [
            pytest.param("discord_url", _DISCORD_WEBHOOK, id="discord_url"),
            pytest.param("download_timeout", 7200, id="download_timeout"),
            pytest.param("max_torrents_to_add", 1, id="max_torrents_to_add"),
            pytest.param("import_wait_mode", "deferred", id="wait_mode"),
        ],
    )
    def test_a_setting_outside_selection_leaves_the_hash_alone(self, setting: str, value: Json) -> None:
        assert make_config(**{setting: value}).selection_hash() == make_config().selection_hash()

    def test_the_order_ids_are_listed_in_leaves_the_hash_alone(self) -> None:
        # These two ids share a slot in a small set, so the set's order follows the order they were listed in.
        # Tracker names change order with each process.
        one = make_config(ignore_anilist_ids=[113415, 1535])
        other = make_config(ignore_anilist_ids=[1535, 113415])
        assert list(one.seadex.ignore_anilist_ids) != list(other.seadex.ignore_anilist_ids)
        assert one.selection_hash() == other.selection_hash()
