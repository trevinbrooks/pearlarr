# pyright: strict, reportPrivateUsage=false
# reportPrivateUsage: the template-grammar pin is white-box by design - it
# guards private wiring (template grammar) that a mis-migration would only
# reveal in the field.
"""The config schema-migration chain, the template splice, and the file rewrite.

`tests/test_config.py::TestSchemaMigration` pins the load-path integration
(in-memory migration + reporting). This module pins the pieces: version
detection, each v0 conversion, the comment-preserving template splice, and
`migrate_config_file`'s backup + atomic-rewrite contract.
"""

import errno
import os
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from pearlarr import config as config_mod
from pearlarr import config_migrations
from pearlarr.boundary import Json
from pearlarr.config import (
    AppConfig,
    ConfigMigration,
    ConfigRewriteError,
    migrate_config_file,
    starter_template_text,
)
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
    """Only an absent key means pre-versioning. Anything not a non-negative int is left to validation."""

    def test_version_shapes(self) -> None:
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

    # Step 3 changes nothing, but whether its change matters depends on qBittorrent's categories, which a file can't
    # show. A wait_mode of off is the user's own and stays.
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
    """The splice keeps the template's docs and defaults. Explicit values take over their lines."""

    def test_unset_keys_keep_the_template_lines(self) -> None:
        rendered = render_migrated_config(starter_template_text(), {"config_version": CONFIG_VERSION})
        # Sample defaults and docs comments survive untouched.
        assert "  verify_ssl: true" in rendered
        assert "# API key of the instance" in rendered
        assert f"config_version: {CONFIG_VERSION}" in rendered

    def test_explicit_values_round_trip_through_yaml(self) -> None:
        mapping: dict[str, Json] = {
            "config_version": CONFIG_VERSION,
            "sonarr": {"url": "http://s:8989", "api_key": "key: with colon", "verify_ssl": False},
            "qbittorrent": {"tags": ["anime", "seadex"], "options": {"REQUESTS_ARGS": {"timeout": 5}}},
            "imports": {"languages_dual": [], "default_quality": None},
        }
        parsed: object = yaml.safe_load(render_migrated_config(starter_template_text(), mapping))
        assert is_json_obj(parsed)
        assert parsed["config_version"] == CONFIG_VERSION
        sonarr = parsed["sonarr"]
        assert is_json_obj(sonarr)
        # A value needing quoting is re-quoted, not corrupted. false overrides
        # the template's sample `true`.
        assert sonarr["api_key"] == "key: with colon"
        assert sonarr["verify_ssl"] is False
        qbit = parsed["qbittorrent"]
        assert is_json_obj(qbit)
        assert qbit["tags"] == ["anime", "seadex"]
        assert qbit["options"] == {"REQUESTS_ARGS": {"timeout": 5}}
        imports = parsed["imports"]
        assert is_json_obj(imports)
        # An explicit empty list and an explicit blank both survive as themselves.
        assert imports["languages_dual"] == []
        assert imports["default_quality"] is None

    def test_long_and_multiline_scalars_survive_the_splice(self) -> None:
        # yaml.safe_dump folds plain scalars at ~80 columns. A single-line
        # splice must never truncate (a password!) or emit an unparseable
        # fragment. Line breaks force the escaped double-quoted style.
        long_value = "word " * 30 + "end"
        mapping: dict[str, Json] = {
            "qbittorrent": {"password": long_value, "username": "line one\nline two"},
        }
        parsed: object = yaml.safe_load(render_migrated_config(starter_template_text(), mapping))
        assert is_json_obj(parsed)
        qbit = parsed["qbittorrent"]
        assert is_json_obj(qbit)
        assert qbit["password"] == long_value
        assert qbit["username"] == "line one\nline two"

    def test_every_template_line_matches_a_splice_shape(self) -> None:
        # The splice regexes encode the generator's line grammar (top-level
        # keys, two-space fields, comments, blanks). A generator format change
        # (wider indent, block defaults, new line shapes) must fail HERE, not
        # silently stop matching and revert user values to template defaults.
        for line in starter_template_text().splitlines():
            assert (
                not line.strip()
                or line.lstrip().startswith("#")
                or config_migrations._TOP_KEY.match(line)
                or config_migrations._FIELD_KEY.match(line)
            ), f"template line matches no splice shape: {line!r}"


class TestMigrateConfigFile:
    """Backup first, template rewrite second, and never touch what is current or unreadable."""

    def _write(self, tmp_path: Path, text: str) -> str:
        path = tmp_path / "config.yml"
        # Bytes, not text: the backup assert compares LF bytes exactly, and
        # write_text would land CRLF on Windows.
        path.write_bytes(text.encode())
        return str(path)

    def test_old_file_is_rewritten_with_backup_and_equal_meaning(self, tmp_path: Path) -> None:
        text = "seadex:\n  public_only: true\nsonarr:\n  url: http://s\n  api_key: hunter2\n"
        path = self._write(tmp_path, text)
        before = AppConfig.load(path)

        # The run path passes the loaded config hash. Matching bytes must not refuse.
        upgrade = migrate_config_file(path, expected_hash=before.config_hash())

        assert upgrade.migration is not None
        assert upgrade.migration.from_version == 0
        backup = path + ".bak"
        assert upgrade.backup_path == backup
        # The backup is the previous bytes exactly. The rewrite is the annotated
        # template carrying the file's values, so the effective config is unchanged.
        assert Path(backup).read_bytes() == text.encode()
        rewritten = Path(path).read_text(encoding="utf-8")
        assert "api_key: hunter2" in rewritten
        assert "public_only" not in rewritten
        assert "# API key of the instance" in rewritten
        after = AppConfig.load(path)
        assert after.migration() is None
        assert after.model_dump() == before.model_dump()

    def test_a_file_with_renamed_keys_is_rewritten_under_the_new_names(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, "config_version: 3\nimports:\n  wait_timeout: 7\nadvanced:\n  cache_time: 3\n")
        before = AppConfig.load(path)

        migrate_config_file(path, expected_hash=before.config_hash())

        rewritten = Path(path).read_text(encoding="utf-8")
        assert "  download_timeout: 7\n" in rewritten
        assert "  refresh_days: 3\n" in rewritten
        assert "wait_timeout" not in rewritten
        assert "cache_time" not in rewritten
        after = AppConfig.load(path)
        assert after.migration() is None
        assert after.model_dump() == before.model_dump()

    @pytest.mark.skipif(os.name != "posix", reason="mode bits are POSIX-only")
    def test_rewrite_and_backup_are_owner_only(self, tmp_path: Path) -> None:
        # Both files carry API keys. Neither may land group/other-readable.
        path = self._write(tmp_path, "seadex:\n  private_releases: allow\n")
        upgrade = migrate_config_file(path)
        assert upgrade.backup_path is not None
        assert (Path(path).stat().st_mode & 0o777) == 0o600
        assert (Path(upgrade.backup_path).stat().st_mode & 0o777) == 0o600

    def test_current_file_is_left_byte_identical(self, tmp_path: Path) -> None:
        text = f"config_version: {CONFIG_VERSION}\nsonarr:\n  url: http://s\n"
        path = self._write(tmp_path, text)
        assert migrate_config_file(path) == ConfigMigration(migration=None, backup_path=None)
        assert Path(path).read_text(encoding="utf-8") == text
        assert not os.path.exists(path + ".bak")

    def test_an_invalid_file_is_never_rewritten(self, tmp_path: Path) -> None:
        # Refusing to rewrite what this version cannot fully read: no partial
        # writes, no backup, the original untouched.
        for text in ("seadex:\n  public_only: true\ntypo_key: 1\n", "just a scalar\n"):
            path = self._write(tmp_path, text)
            with pytest.raises(ValidationError):
                migrate_config_file(path)
            assert Path(path).read_text(encoding="utf-8") == text
            assert not os.path.exists(path + ".bak")

    def test_a_long_secret_survives_the_rewrite_end_to_end(self, tmp_path: Path) -> None:
        # Regression: yaml's default scalar folding once truncated any spaced
        # value past ~80 columns during the splice - for a password, silent
        # corruption the success message would have papered over.
        password = "correct horse battery staple " * 5 + "end"
        path = self._write(tmp_path, f"seadex:\n  public_only: true\nqbittorrent:\n  password: '{password}'\n")
        upgrade = migrate_config_file(path)
        assert upgrade.migration is not None
        loaded = AppConfig.load(path)
        assert loaded.qbittorrent.password is not None
        assert loaded.qbittorrent.password.get_secret_value() == password

    def test_a_render_that_does_not_round_trip_is_refused_before_any_write(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The pre-replace re-parse is the last line of defense against a splice
        # defect: refuse cleanly, write nothing (not even the backup).
        text = "seadex:\n  public_only: true\n"
        path = self._write(tmp_path, text)

        def corrupt_render(template: str, config: object) -> str:
            return "seadex:\n  want_best: false\n"

        monkeypatch.setattr(config_mod, "render_migrated_config", corrupt_render)
        with pytest.raises(ConfigRewriteError, match="left untouched"):
            migrate_config_file(path)
        assert Path(path).read_text(encoding="utf-8") == text
        assert not os.path.exists(path + ".bak")
        assert not os.path.exists(path + ".tmp")

    def test_a_failed_swap_leaves_no_sibling_files_behind(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # ENOSPC/EBUSY failure mid-swap (a single-file bind mount fails here
        # every run): the config survives untouched and both this run's
        # siblings go - the torn temp file (it carries API keys) and the
        # backup of a config that was never replaced.
        text = "seadex:\n  private_releases: allow\n"
        path = self._write(tmp_path, text)

        def refuse_replace(src: str, dst: str) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(config_mod.os, "replace", refuse_replace)
        with pytest.raises(OSError, match="disk full"):
            migrate_config_file(path)
        assert Path(path).read_text(encoding="utf-8") == text
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yml"]

    def test_a_backup_that_cannot_be_written_fails_with_its_own_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The disk fills before the backup lands, so the cleanup has no backup to remove. The error that
        # comes out is still the full disk, which is the reason the log gives for the failed rewrite.
        path = self._write(tmp_path, "seadex:\n  private_releases: allow\n")
        real_open = os.open

        def no_room_for_the_backup(target: str, flags: int, mode: int = 0o777) -> int:
            if target.endswith(".bak"):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_open(target, flags, mode)

        monkeypatch.setattr(config_mod.os, "open", no_room_for_the_backup)
        with pytest.raises(OSError, match="No space left on device"):
            migrate_config_file(path)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yml"]

    def test_a_file_changed_since_the_load_is_refused(self, tmp_path: Path) -> None:
        # The rewrite re-reads the file, so a write landing after the load
        # would otherwise be validated against itself - even a torn one. The
        # loaded config hash refuses anything but the exact bytes the run uses.
        path = self._write(tmp_path, "seadex:\n  public_only: true\n")
        loaded = AppConfig.load(path)
        torn = "seadex:\n  public_"
        Path(path).write_bytes(torn.encode())

        with pytest.raises(ConfigRewriteError, match="changed while"):
            migrate_config_file(path, expected_hash=loaded.config_hash())
        assert Path(path).read_text(encoding="utf-8") == torn
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yml"]

    def test_an_env_rescued_file_is_rewritten_without_the_env_values(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # A file value the env override rescues loads and runs fine, so the
        # rewrite must accept it too (it validates with the same overrides) -
        # while the written file keeps the file's own values: env secrets
        # never land on disk.
        monkeypatch.setenv("PEARLARR_SEADEX__PRIVATE_RELEASES", "warn")
        monkeypatch.setenv("PEARLARR_SONARR__API_KEY", "env-secret")
        text = "config_version: 2\nseadex:\n  private_releases: junk\nsonarr:\n  url: http://s\n"
        path = self._write(tmp_path, text)

        upgrade = migrate_config_file(path)

        assert upgrade.migration is not None
        assert upgrade.migration.from_version == 2
        rewritten = Path(path).read_text(encoding="utf-8")
        assert "private_releases: junk" in rewritten
        assert "env-secret" not in rewritten
        assert upgrade.backup_path is not None
        assert "env-secret" not in Path(upgrade.backup_path).read_text(encoding="utf-8")

    @pytest.mark.skipif(os.name != "posix", reason="symlink creation needs privileges on Windows")
    def test_a_symlinked_config_rewrites_the_target_and_keeps_the_link(self, tmp_path: Path) -> None:
        # Nix/Ansible/compose configs arrive as symlinks. os.replace on the
        # link path would swap the LINK for a regular file, silently detaching
        # the managed target - resolve first, rewrite the target in place.
        store = tmp_path / "store"
        store.mkdir()
        target = store / "real.yml"
        target.write_bytes(b"seadex:\n  public_only: true\n")
        link = tmp_path / "config.yml"
        link.symlink_to(target)

        upgrade = migrate_config_file(str(link))

        assert upgrade.migration is not None
        assert link.is_symlink()
        assert f"config_version: {CONFIG_VERSION}" in target.read_text(encoding="utf-8")
        # The backup lands beside the target, not beside the link.
        assert upgrade.backup_path == os.path.realpath(target) + ".bak"
        assert (store / "real.yml.bak").exists()
        assert not (tmp_path / "config.yml.bak").exists()
