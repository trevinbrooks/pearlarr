# pyright: strict
"""Tests for bringing an older config file forward: each step's notes, the render into the template, the rewrite.

They cover `pearlarr/config_migrations.py` and `migrate_config_file` in `pearlarr/config.py`. A file a release wrote
says no version (from before 1.0.0), 1 (1.0), 2 (1.1), 3 (1.2 to 1.5) or 7 (1.6 on). Versions 4 to 6 never shipped,
so steps 4 to 7 are tested from a version 3 file. What a load reports for an older file is in
`tests/test_config.py::TestOlderFiles`, `pearlarr config migrate` is in `tests/test_cli_config.py`, and the rewrite
at a run's start is in `tests/test_cli_config_load.py`.
"""

import errno
import os
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from pearlarr import config as config_mod
from pearlarr.boundary import Json
from pearlarr.config import AppConfig, ConfigRewriteError, migrate_config_file, starter_template_text
from pearlarr.config_migrations import (
    CONFIG_VERSION,
    MigrationOutcome,
    declared_version,
    migrate_mapping,
    render_migrated_config,
)
from pearlarr.json_narrow import is_json_obj

# A file made from a 1.5 release's template, filled in for Sonarr and with the AniDB lists switched off. It is
# version 3 and holds every line of that template a later step converts.
_FILE_FROM_1_5 = """\
config_version: 3
sonarr:
  url: http://sonarr:8989
  api_key: sonarr-key
  ignore_movies_in_radarr: false
seadex:
  use_torrent_hash_to_filter: false
imports:
  wait_mode: hybrid
  wait_timeout: 3600
  ready_timeout: 600
  mode: auto
  pending_max_age_days: 14
  digest_interval: 300
advanced:
  cache_time: 1
mappings:
  anime_mappings:
  anidb_mappings: false
  anibridge_mappings:
"""

# The notes a migration gives, word for word. A note is the only word a user gets that a setting changed.
_PUBLIC_ONLY_DROPPED = "seadex.public_only was replaced by seadex.private_releases - dropped (behavior unchanged)"
_CATEGORY_MOVED_TO_EACH_ARR = (
    "imports.post_import_category is now per-arr - moved to sonarr.post_import_category "
    "and radarr.post_import_category (same value, same behavior)"
)
_WAITING_NOW_ON = (
    "imports.wait_mode now defaults to blocking (wait for downloads, then import them) - "
    "set it to off to keep the previous disabled behavior"
)
_CATEGORY_NOW_ADOPTED = (
    "an omitted torrent_category / post_import_category now adopts the matching category of that "
    "arr's own qBittorrent download client - an explicit value overrides it, and an explicit "
    'blank ("") keeps no category at all'
)
_PENDING_MAX_AGE_DROPPED = (
    "imports.pending_max_age_days was removed - dropped "
    "(a pending import now stays tracked until it imports or leaves qBittorrent)"
)
_IGNORE_MOVIES_WAS_OFF = "sonarr.ignore_movies_in_radarr was removed - dropped (it was off, so nothing changes)"
_IGNORE_MOVIES_WAS_ON = (
    "sonarr.ignore_movies_in_radarr was removed - dropped (Sonarr now checks a movie Radarr also has, "
    "so it can be grabbed for Sonarr too. To ignore one, unmonitor its episode in Sonarr and turn on "
    "sonarr.ignore_unmonitored)"
)
_HASH_FILTER_WAS_OFF = "seadex.use_torrent_hash_to_filter was removed - dropped (it was off, so nothing changes)"
_HASH_FILTER_WAS_ON = (
    "seadex.use_torrent_hash_to_filter was removed - dropped (a release is now compared with the files "
    "the arr has, by release group and file size, so one whose files are gone or changed is grabbed "
    "again even if Pearlarr grabbed it before. To ignore a title, add its AniList ID to "
    "seadex.ignore_anilist_ids)"
)
_EVERY_KEY_RENAMED = (
    "config keys were renamed - imports.wait_timeout is now imports.download_timeout; "
    "imports.ready_timeout is now imports.import_timeout; "
    "imports.digest_interval is now imports.progress_line_interval; "
    "imports.mode is now imports.import_mode; "
    "advanced.cache_time is now mappings.refresh_days; "
    "mappings.anime_mappings is now mappings.anime_ids; "
    "mappings.anidb_mappings is now mappings.anime_lists; "
    "mappings.anibridge_mappings is now mappings.anibridge (same values, same behavior)"
)
_HYBRID_REWRITTEN = "imports.wait_mode hybrid was removed - rewritten to blocking (the same behavior)"


def _read(text: str) -> dict[str, Json]:
    """`text` read as a config file's mapping, the way a load reads it."""

    mapping: object = yaml.safe_load(text)
    assert is_json_obj(mapping)
    return mapping


def _config_file(tmp_path: Path, text: str) -> Path:
    """`text` written as `config.yml`, byte for byte, so its newlines stay LF on every platform."""

    path = tmp_path / "config.yml"
    path.write_bytes(text.encode())
    return path


class TestDeclaredVersion:
    """Only an absent key means a file from before versioning. Anything not a non-negative int is left to validation."""

    def test_a_version_is_a_whole_number_from_zero_up_and_no_key_is_zero(self) -> None:
        assert declared_version({}) == 0
        assert declared_version({"config_version": 3}) == 3
        assert declared_version({"config_version": 0}) == 0
        # Blank means default (like every blank key), bools are ints to Python
        # but not versions, strings and negatives are validation's problem.
        assert declared_version({"config_version": None}) is None
        assert declared_version({"config_version": True}) is None
        assert declared_version({"config_version": "1"}) is None
        assert declared_version({"config_version": -3}) is None


class TestMigrateMapping:
    """A mapping read from an older file is brought to the current version in place, and the notes say what changed.

    A step that finds nothing of its own says nothing, except step 3: its note goes to every file before version 3.
    """

    # Step 3 rewrites nothing and notes every file it sees: whether its change matters depends on each arr's
    # download client and the environment, which a file can't show. A wait_mode of off is the user's own and stays.
    @pytest.mark.parametrize(
        ("version", "notes"),
        [
            pytest.param(2, (_CATEGORY_NOW_ADOPTED,), id="version-2"),
            pytest.param(3, (), id="version-3"),
        ],
    )
    def test_a_file_with_nothing_to_convert_is_told_only_of_the_category_change_before_version_3(
        self,
        version: int,
        notes: tuple[str, ...],
    ) -> None:
        mapping = _read(f"config_version: {version}\nimports:\n  wait_mode: 'off'\n")

        outcome = migrate_mapping(mapping)

        assert mapping == {"config_version": CONFIG_VERSION, "imports": {"wait_mode": "off"}}
        assert outcome == MigrationOutcome(from_version=version, notes=notes)

    def test_a_file_with_no_version_comes_through_steps_1_to_3_in_order(self) -> None:
        # public_only is from before 1.0.0, and a file that doesn't set wait_mode gets step 2's note.
        mapping = _read("seadex:\n  public_only: false\n")

        outcome = migrate_mapping(mapping)

        assert mapping == {"config_version": CONFIG_VERSION, "seadex": {}}
        assert outcome == MigrationOutcome(
            from_version=0,
            notes=(_PUBLIC_ONLY_DROPPED, _WAITING_NOW_ON, _CATEGORY_NOW_ADOPTED),
        )

    def test_a_version_1_post_import_category_moves_onto_both_arrs_a_blank_one_included(self) -> None:
        mapping = _read(
            "config_version: 1\n"
            "sonarr:\n  url: http://sonarr:8989\n"
            "radarr:\n"
            "imports:\n  post_import_category: seadex-done\n  wait_mode: 'off'\n"
        )

        outcome = migrate_mapping(mapping)

        assert mapping == {
            "config_version": CONFIG_VERSION,
            "sonarr": {"url": "http://sonarr:8989", "post_import_category": "seadex-done"},
            "radarr": {"post_import_category": "seadex-done"},
            "imports": {"wait_mode": "off"},
        }
        assert outcome == MigrationOutcome(
            from_version=1,
            notes=(_CATEGORY_MOVED_TO_EACH_ARR, _CATEGORY_NOW_ADOPTED),
        )

    # Version 2 turned waiting on by default. The 1.0 template wrote wait_mode: 'off', and a bare off reads as false.
    @pytest.mark.parametrize(
        ("imports", "notes"),
        [
            pytest.param("imports:\n  wait_mode: 'off'\n", (_CATEGORY_NOW_ADOPTED,), id="off"),
            pytest.param("imports:\n  wait_mode: off\n", (_CATEGORY_NOW_ADOPTED,), id="bare-off"),
            pytest.param("imports:\n  wait_mode:\n", (_WAITING_NOW_ON, _CATEGORY_NOW_ADOPTED), id="blank"),
            pytest.param("imports:\n  poll_interval: 30\n", (_WAITING_NOW_ON, _CATEGORY_NOW_ADOPTED), id="not-there"),
            pytest.param("", (_WAITING_NOW_ON, _CATEGORY_NOW_ADOPTED), id="no-imports-group"),
        ],
    )
    def test_a_version_1_file_that_left_wait_mode_to_its_default_is_told_waiting_is_now_on(
        self,
        imports: str,
        notes: tuple[str, ...],
    ) -> None:
        outcome = migrate_mapping(_read(f"config_version: 1\n{imports}"))

        assert outcome == MigrationOutcome(from_version=1, notes=notes)

    def test_a_file_from_1_5_comes_through_steps_4_to_7_in_order(self) -> None:
        mapping = _read(_FILE_FROM_1_5)

        outcome = migrate_mapping(mapping)

        assert mapping == {
            "config_version": CONFIG_VERSION,
            "sonarr": {"url": "http://sonarr:8989", "api_key": "sonarr-key"},
            "seadex": {},
            "imports": {
                "wait_mode": "blocking",
                "download_timeout": 3600,
                "import_timeout": 600,
                "progress_line_interval": 300,
                "import_mode": "auto",
            },
            "advanced": {},
            "mappings": {"refresh_days": 1, "anime_ids": None, "anime_lists": False, "anibridge": None},
        }
        assert outcome == MigrationOutcome(
            from_version=3,
            notes=(
                _PENDING_MAX_AGE_DROPPED,
                _IGNORE_MOVIES_WAS_OFF,
                _HASH_FILTER_WAS_OFF,
                _EVERY_KEY_RENAMED,
                _HYBRID_REWRITTEN,
            ),
        )

    # A blank or false value was off. Any other value was on: a quoted "true" loaded as on.
    @pytest.mark.parametrize(
        ("line", "note"),
        [
            pytest.param("  ignore_movies_in_radarr: true\n", _IGNORE_MOVIES_WAS_ON, id="on"),
            pytest.param("  ignore_movies_in_radarr: 'true'\n", _IGNORE_MOVIES_WAS_ON, id="quoted-on"),
            pytest.param("  ignore_movies_in_radarr: false\n", _IGNORE_MOVIES_WAS_OFF, id="off"),
            pytest.param("  ignore_movies_in_radarr:\n", _IGNORE_MOVIES_WAS_OFF, id="blank"),
        ],
    )
    def test_ignore_movies_in_radarr_is_dropped_saying_what_changes_if_it_was_on(self, line: str, note: str) -> None:
        mapping = _read(f"config_version: 3\nsonarr:\n{line}")

        outcome = migrate_mapping(mapping)

        assert mapping == {"config_version": CONFIG_VERSION, "sonarr": {}}
        assert outcome == MigrationOutcome(from_version=3, notes=(note,))

    # A blank or false value was off. Any other value was on: a quoted "true" loaded as on.
    @pytest.mark.parametrize(
        ("line", "note"),
        [
            pytest.param("  use_torrent_hash_to_filter: true\n", _HASH_FILTER_WAS_ON, id="on"),
            pytest.param("  use_torrent_hash_to_filter: 'true'\n", _HASH_FILTER_WAS_ON, id="quoted-on"),
            pytest.param("  use_torrent_hash_to_filter: false\n", _HASH_FILTER_WAS_OFF, id="off"),
            pytest.param("  use_torrent_hash_to_filter:\n", _HASH_FILTER_WAS_OFF, id="blank"),
        ],
    )
    def test_use_torrent_hash_to_filter_is_dropped_saying_what_changes_if_it_was_on(self, line: str, note: str) -> None:
        mapping = _read(f"config_version: 3\nseadex:\n{line}")

        outcome = migrate_mapping(mapping)

        assert mapping == {"config_version": CONFIG_VERSION, "seadex": {}}
        assert outcome == MigrationOutcome(from_version=3, notes=(note,))

    def test_cache_time_moves_into_a_mappings_group_the_file_does_not_have(self) -> None:
        mapping = _read("config_version: 3\nadvanced:\n  cache_time: 3\n")

        migrate_mapping(mapping)

        assert mapping == {"config_version": CONFIG_VERSION, "advanced": {}, "mappings": {"refresh_days": 3}}

    def test_an_old_key_stays_when_its_new_name_is_already_set(self) -> None:
        # No release wrote both names, but a user who adds the new one to a version 3 file by hand has both. The
        # old key stays for validation to refuse, so the value under the new name is never replaced.
        mapping = _read("config_version: 3\nimports:\n  wait_timeout: 3600\n  download_timeout: 7200\n")

        migrate_mapping(mapping)

        assert mapping == {
            "config_version": CONFIG_VERSION,
            "imports": {"wait_timeout": 3600, "download_timeout": 7200},
        }

    def test_a_group_written_as_a_value_is_left_for_validation_to_refuse_by_name(self, tmp_path: Path) -> None:
        # A URL written on the group's own line, in a file whose category step 2 moves into that group.
        path = _config_file(
            tmp_path,
            "config_version: 1\nsonarr: http://sonarr:8989\nimports:\n  post_import_category: seadex-done\n",
        )

        with pytest.raises(ValidationError) as refused:
            AppConfig.load(str(path))

        (error,) = refused.value.errors()
        assert error["loc"] == ("sonarr",)


class TestRenderMigratedConfig:
    """A migrated config rendered into the starter template: its values on their keys' lines, every other line kept."""

    def test_a_config_that_sets_one_field_gives_the_template_with_only_that_line_changed(self) -> None:
        template = starter_template_text()
        config: dict[str, Json] = {"config_version": CONFIG_VERSION, "imports": {"wait_mode": "deferred"}}

        rendered = render_migrated_config(template, config)

        assert rendered == template.replace("  wait_mode: blocking\n", "  wait_mode: deferred\n")

    def test_every_key_in_the_template_takes_its_value_from_the_config(self) -> None:
        # Each key gets a value of its own, so a template line the render passes over reads back as its sample. The
        # render checks no value, so these needn't be settings a config could hold.
        template = starter_template_text()
        config: dict[str, Json] = {
            top: {key: f"{top}.{key}" for key in fields} if is_json_obj(fields) else top
            for top, fields in _read(template).items()
        }

        assert _read(render_migrated_config(template, config)) == config

    @pytest.mark.parametrize(
        ("group", "key", "value"),
        [
            pytest.param("sonarr", "verify_ssl", False, id="false-over-the-sample-true"),
            pytest.param("imports", "wait_mode", None, id="blank-over-the-sample-blocking"),
            # An empty category means no category, where a blank one takes the arr's own.
            pytest.param("sonarr", "post_import_category", "", id="empty"),
            pytest.param("qbittorrent", "options", {"REQUESTS_ARGS": {"timeout": 5}}, id="mapping"),
            pytest.param("qbittorrent", "password", "hunter2: #1", id="needs-quotes"),
            pytest.param(
                "qbittorrent", "password", "correct horse battery staple " * 3 + "end", id="longer-than-a-line"
            ),
            # What a password written as a YAML `|` block reads as.
            pytest.param("qbittorrent", "password", "hunter2\n", id="ending-in-a-line-break"),
        ],
    )
    def test_a_value_reads_back_from_the_render_as_itself(self, group: str, key: str, value: Json) -> None:
        config: dict[str, Json] = {"config_version": CONFIG_VERSION, group: {key: value}}

        read = _read(render_migrated_config(starter_template_text(), config))[group]

        assert is_json_obj(read)
        assert read[key] == value


class TestMigrateConfigFile:
    """An older file is rewritten at the current version with the same settings, its old bytes kept as `.bak`.

    A rewrite that fails or is refused leaves the config as it was.
    """

    def test_an_old_file_is_rewritten_with_the_same_settings_beside_a_backup_of_its_old_bytes(
        self,
        tmp_path: Path,
    ) -> None:
        path = _config_file(tmp_path, _FILE_FROM_1_5)
        before = AppConfig.load(str(path))

        upgrade = migrate_config_file(str(path))

        after = AppConfig.load(str(path))
        assert after.migration() is None
        assert after.model_dump() == before.model_dump()
        assert upgrade.migration == before.migration()
        assert upgrade.backup_path == f"{path}.bak"
        assert Path(f"{path}.bak").read_bytes() == _FILE_FROM_1_5.encode()

    @pytest.mark.skipif(os.name != "posix", reason="mode bits are POSIX-only")
    def test_the_rewrite_and_its_backup_are_owner_only(self, tmp_path: Path) -> None:
        # Both hold API keys.
        path = _config_file(tmp_path, _FILE_FROM_1_5)

        migrate_config_file(str(path))

        assert (path.stat().st_mode & 0o777) == 0o600
        assert (Path(f"{path}.bak").stat().st_mode & 0o777) == 0o600

    @pytest.mark.skipif(os.name != "posix", reason="mode bits are POSIX-only")
    def test_a_backup_already_there_and_readable_by_others_is_owner_only_after(self, tmp_path: Path) -> None:
        # A copy the user made by hand, readable by others like any file they write. The rewrite's backup takes its
        # place, and it holds the API keys.
        path = _config_file(tmp_path, _FILE_FROM_1_5)
        backup = tmp_path / "config.yml.bak"
        backup.write_bytes(_FILE_FROM_1_5.encode())
        backup.chmod(0o644)

        migrate_config_file(str(path))

        assert (backup.stat().st_mode & 0o777) == 0o600

    @pytest.mark.skipif(os.name != "posix", reason="symlink creation needs privileges on Windows")
    def test_a_symlinked_config_rewrites_the_target_and_keeps_the_link(self, tmp_path: Path) -> None:
        # Nix, Ansible and compose setups hand the config over as a link. Replacing the link with a file would
        # detach it from the file they manage.
        store = tmp_path / "store"
        store.mkdir()
        target = store / "real.yml"
        target.write_bytes(_FILE_FROM_1_5.encode())
        link = tmp_path / "config.yml"
        link.symlink_to(target)

        upgrade = migrate_config_file(str(link))

        assert link.is_symlink()
        assert f"config_version: {CONFIG_VERSION}\n" in target.read_text(encoding="utf-8")
        assert upgrade.backup_path == f"{os.path.realpath(target)}.bak"
        assert (store / "real.yml.bak").read_bytes() == _FILE_FROM_1_5.encode()

    def test_a_file_that_leaves_its_api_key_to_the_environment_is_rewritten_without_it(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Docker users often keep keys in the environment. The rewrite checks its settings with the overrides a
        # load applies, and a run hands it the hash its load took with them.
        monkeypatch.setenv("PEARLARR_SONARR__API_KEY", "sonarr-env-key")
        path = _config_file(tmp_path, "config_version: 3\nsonarr:\n  url: http://sonarr:8989\n")
        loaded = AppConfig.load(str(path))

        migrate_config_file(str(path), expected_hash=loaded.config_hash())

        rewritten = path.read_text(encoding="utf-8")
        assert f"config_version: {CONFIG_VERSION}\n" in rewritten
        assert "sonarr-env-key" not in rewritten

    def test_a_file_changed_since_the_load_is_refused(self, tmp_path: Path) -> None:
        # The rewrite reads the file again, so bytes written after the load, even a torn write, would be checked
        # against themselves. The hash of what the run loaded refuses anything else.
        path = _config_file(tmp_path, _FILE_FROM_1_5)
        loaded = AppConfig.load(str(path))
        torn = b"config_version: 3\nsonarr:\n  url: http://son"
        path.write_bytes(torn)

        with pytest.raises(ConfigRewriteError, match="changed while"):
            migrate_config_file(str(path), expected_hash=loaded.config_hash())

        assert path.read_bytes() == torn
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yml"]

    # The render stands in for a fault in the splice: no file makes the real render read back differently.
    @pytest.mark.parametrize(
        "render",
        [
            pytest.param("seadex:\n  want_best: false\n", id="other-settings"),
            pytest.param("seadex:\n  want_bset: false\n", id="settings-that-do-not-validate"),
            pytest.param("seadex: [\n", id="text-that-is-not-yaml"),
        ],
    )
    def test_a_render_that_does_not_read_back_as_the_same_settings_is_refused_before_any_write(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        render: str,
    ) -> None:
        path = _config_file(tmp_path, _FILE_FROM_1_5)

        def faulty_render(template: str, config: Mapping[str, Json]) -> str:
            return render

        monkeypatch.setattr(config_mod, "render_migrated_config", faulty_render)
        with pytest.raises(ConfigRewriteError, match="would have changed its settings"):
            migrate_config_file(str(path))

        assert path.read_bytes() == _FILE_FROM_1_5.encode()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yml"]

    def test_a_backup_that_cannot_be_written_leaves_the_config_as_it_was(self, tmp_path: Path) -> None:
        # A folder at the backup's path stands for a backup that can't be written: a full disk, or a path something
        # else took. The config isn't replaced until its backup is written, and the rewrite's temp file goes.
        path = _config_file(tmp_path, _FILE_FROM_1_5)
        (tmp_path / "config.yml.bak").mkdir()

        with pytest.raises(OSError):  # IsADirectoryError on POSIX, PermissionError on Windows
            migrate_config_file(str(path))

        assert path.read_bytes() == _FILE_FROM_1_5.encode()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yml", "config.yml.bak"]

    def test_a_failed_swap_leaves_no_files_beside_the_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The refused replace stands in for a config bind-mounted into Docker as a single file, which can't be
        # replaced and fails here every run. The temp file (it holds the API keys) and the backup of a config that
        # was never replaced both go.
        path = _config_file(tmp_path, _FILE_FROM_1_5)

        def refuse_replace(src: str, dst: str) -> None:
            raise OSError(errno.EBUSY, "Device or resource busy")

        monkeypatch.setattr(os, "replace", refuse_replace)
        with pytest.raises(OSError):
            migrate_config_file(str(path))

        assert path.read_bytes() == _FILE_FROM_1_5.encode()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yml"]
