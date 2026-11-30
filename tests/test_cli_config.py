# pyright: strict
"""Tests for the `config` commands, checked by what a user sees.

They cover `config init`, `config validate`, `config show` and `config migrate`. Each test calls the command's
function, which returns the bool the CLI turns into its exit code, and reads its stdout and stderr and the config file
it writes or leaves alone. `config init` into a read-only data directory and `config validate` on a config it can't
read are in `test_cli_run_output.py`.
"""

import os
from pathlib import Path

import pytest

from pearlarr.cli import config_init, config_migrate, config_show, config_validate
from pearlarr.config_migrations import CONFIG_VERSION
from pearlarr.paths import resolve_paths
from pearlarr.runlock import single_instance_lock

from .cli_builders import starter_text, write_data_dir_config


class TestConfigInit:
    """config init writes the template but never clobbers without --force."""

    def test_init_writes_then_refuses_then_forces(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        config = tmp_path / "config.yml"

        assert config_init() is True
        assert config.exists()
        if os.name == "posix":
            # The starter will be filled with API keys: it must land owner-only.
            assert (config.stat().st_mode & 0o777) == 0o600

        # A filled-in config must survive an accidental re-run. The refusal is
        # a stderr line.
        config.write_text("sonarr: {url: http://mine}")
        assert config_init() is False
        assert config.read_text() == "sonarr: {url: http://mine}"
        assert "--force" in capsys.readouterr().err

        assert config_init(force=True) is True
        assert config.read_text() == starter_text()
        # The write is proven by the file content above. Drain the post-force echo so
        # it can't spill to the terminal under `-s` (output after a mid-test
        # readouterr() is flushed there at teardown when global capture is off).
        capsys.readouterr()


class TestConfigInspection:
    """`config validate` / `config show`: report cleanly, never write files."""

    def test_validate_missing_file_points_at_init_and_writes_nothing(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert config_validate() is False
        assert "config init" in capsys.readouterr().err
        assert not os.path.exists(resolve_paths().config_file)

    def test_validate_lists_the_bad_keys(self, capsys: pytest.CaptureFixture[str]) -> None:
        write_data_dir_config("sonar:\n  url: x\n")
        assert config_validate() is False
        err = capsys.readouterr().err
        assert "Invalid configuration" in err
        assert "  - sonar: unknown key" in err

    def test_validate_reports_malformed_yaml_cleanly(self, capsys: pytest.CaptureFixture[str]) -> None:
        write_data_dir_config('sonarr:\n  api_key: "hunter2\n')
        assert config_validate() is False
        captured = capsys.readouterr()
        assert "Unreadable YAML" in captured.err
        # Never str(e): its snippet quotes the offending (credential) line.
        assert "hunter2" not in captured.err + captured.out

    def test_validate_reports_what_a_run_would_use(self, capsys: pytest.CaptureFixture[str]) -> None:
        write_data_dir_config("sonarr:\n  url: http://sonarr:8989\n  api_key: k\n")
        assert config_validate() is True
        out = capsys.readouterr().out
        assert "OK" in out
        assert "sonarr:      configured" in out
        assert "radarr:      not configured" in out
        assert "dry runs only" in out  # no qbittorrent credentials -> nothing is grabbed

    def test_show_masks_set_secrets_and_keeps_unset_ones_null(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        write_data_dir_config(
            "sonarr:\n  url: http://sonarr:8989\n  api_key: hunter2\n"
            "notifications:\n  discord_url: https://discord.com/api/webhooks/1/tok\n"
        )
        assert config_show() is True
        out = capsys.readouterr().out
        assert "hunter2" not in out
        assert "tok" not in out
        assert "api_key: REDACTED" in out
        assert "discord_url: REDACTED" in out
        # The unset radarr key stays null: "is it even set?" must stay answerable.
        assert "api_key: null" in out

    def test_validate_reports_an_old_schema_with_its_conversions(self, capsys: pytest.CaptureFixture[str]) -> None:
        # Valid-but-old is a status fact, not a failure: the run migrates it in
        # memory, and validate names the command that updates the file itself.
        write_data_dir_config("seadex:\n  private_releases: allow\n")
        assert config_validate() is True
        out = capsys.readouterr().out
        assert "OK" in out
        assert "older config schema" in out
        assert "config migrate" in out
        assert "'allow'" in out

    def test_validate_names_the_missing_half_of_a_connection_pair(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        write_data_dir_config("radarr:\n  url: http://radarr:7878\n")
        assert config_validate() is True  # the file itself is valid
        assert "radarr.api_key is not set" in capsys.readouterr().out

    def test_show_masks_the_options_block_and_url_logins(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        write_data_dir_config(
            "sonarr:\n  url: http://user:basicpass@sonarr:8989\n  api_key: k\n"
            "qbittorrent:\n"
            "  host: http://qbit:8080\n"
            "  username: qbcanaryuser\n"
            "  password: hunter2\n"
            "  options:\n    REQUESTS_ARGS:\n      headers:\n        Authorization: Bearer sekrit\n"
        )
        assert config_show() is True
        out = capsys.readouterr().out
        # The free-form options block can hide credentials under any key name
        # (auth headers, proxy URLs), so every value under it is masked...
        assert "sekrit" not in out
        assert "REQUESTS_ARGS: REDACTED" in out
        # ...as are qBittorrent credentials and a login embedded in a URL (the
        # host survives, so the dump still shows where the arr points).
        # The username canary must not collide with legitimate output - a
        # literal "admin" false-positives on Windows CI's runneradmin paths.
        assert "hunter2" not in out
        assert "qbcanaryuser" not in out
        assert "basicpass" not in out
        assert "url: http://REDACTED@sonarr:8989" in out

    def test_show_missing_file_fails_cleanly(self, capsys: pytest.CaptureFixture[str]) -> None:
        # The failure hint is stderr-only: `config show > cfg.yml` must not
        # capture error text as if it were config.
        assert config_show() is False
        captured = capsys.readouterr()
        assert "config init" in captured.err
        assert captured.out == ""


class TestConfigMigrate:
    """`config migrate`: rewrites an old-schema file behind a backup. Current files untouched."""

    def test_migrates_an_old_file_keeping_values_and_a_backup(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        text = "seadex:\n  public_only: true\nsonarr:\n  url: http://s\n  api_key: hunter2\n"
        config = write_data_dir_config(text)

        assert config_migrate() is True

        out = capsys.readouterr().out
        assert "previous file saved as" in out
        assert "public_only" in out
        # The command echoes paths and notes, never config values.
        assert "hunter2" not in out
        assert Path(f"{config}.bak").read_text(encoding="utf-8") == text
        migrated = config.read_text(encoding="utf-8")
        assert "api_key: hunter2" in migrated
        assert "public_only" not in migrated
        assert f"config_version: {CONFIG_VERSION}" in migrated

    def test_a_current_file_is_nothing_to_do(self, capsys: pytest.CaptureFixture[str]) -> None:
        text = f"config_version: {CONFIG_VERSION}\nsonarr:\n  url: http://s\n"
        config = write_data_dir_config(text)

        assert config_migrate() is True

        assert "nothing to do" in capsys.readouterr().out
        assert config.read_text(encoding="utf-8") == text
        assert not os.path.exists(f"{config}.bak")

    def test_missing_file_points_at_init_and_writes_nothing(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        assert config_migrate() is False
        assert "config init" in capsys.readouterr().err
        assert not os.path.exists(resolve_paths().config_file)

    def test_an_invalid_file_reports_and_stays_untouched(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        text = "seadex:\n  public_only: true\ntypo_key: 1\n"
        config = write_data_dir_config(text)

        assert config_migrate() is False

        err = capsys.readouterr().err
        assert "Invalid configuration" in err
        assert "typo_key" in err
        assert config.read_text(encoding="utf-8") == text
        assert not os.path.exists(f"{config}.bak")

    def test_refuses_while_a_run_holds_the_lock(self, capsys: pytest.CaptureFixture[str]) -> None:
        # A run rewrites an old config itself, under the same lock: the two
        # writers must never meet on the backup and temp files.
        text = "seadex:\n  public_only: true\n"
        config = write_data_dir_config(text)
        data_dir = resolve_paths().data_dir

        with single_instance_lock(data_dir):
            assert config_migrate() is False

        assert capsys.readouterr().err == f"Another Pearlarr run is active in {data_dir} - not modifying the config\n"
        assert config.read_text(encoding="utf-8") == text
        assert not os.path.exists(f"{config}.bak")
