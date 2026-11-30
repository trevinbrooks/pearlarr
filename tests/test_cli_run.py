# pyright: strict
"""Tests for which arrs a run takes and how it refuses or fails, checked by what a user sees.

They cover `run single`'s flags, arrs left unconfigured, a run that fails on qBittorrent, an arr, the mapping sources
or the config, a missing config, and a second run while another holds the lock. Most tests run the real CLI through
`CliRunner` and read its exit code and output. A test calls `run_single` instead, which returns the bool the CLI turns
into its exit code, when a run would go on to an arr or when only that bool tells a skipped run from one that raises,
and `configured_arrs` is called on its own. `invoke_offline` runs the CLI with every httpx request refused, so a run
that gets past where it should stop fails instead of reaching the network.
"""

import logging
import os
from pathlib import Path
from typing import NoReturn

import httpx
import pytest
import respx
from typer.testing import CliRunner

from pearlarr.bootstrap import configured_arrs
from pearlarr.cli import pearlarr_cli, run_single
from pearlarr.config import AppConfig, Arr, ArrTarget
from pearlarr.log import LOG_NAME
from pearlarr.output import Diagnostic, FileLogRenderer, Severity
from pearlarr.paths import AppPaths, resolve_paths
from pearlarr.runlock import single_instance_lock
from pearlarr.wait_types import ImportWaitMode

from .cli_builders import (
    SKIP_NOTES,
    invoke_offline,
    nothing_configured_line,
    plain_lines,
    starter_text,
    write_current_config,
    write_data_dir_config,
)
from .fakes import install_recording_hub


class _RunArrsRecorder:
    """A fake `bootstrap.run_arrs` that records the arrs, dry run and wait mode `run_single` asks it for."""

    def __init__(self) -> None:
        self.arrs: list[tuple[Arr, int | None]] | None = None
        self.dry_run: bool | None = None
        self.import_wait_mode: ImportWaitMode | None = None

    def __call__(
        self,
        arrs: list[tuple[Arr, int | None]],
        *,
        paths: AppPaths,
        logger: logging.Logger,
        file_log_renderer: FileLogRenderer,
        explicit_selection: bool = False,
        dry_run: bool = False,
        import_wait_mode: ImportWaitMode | None = None,
        log_level: str | None = None,
        retry_note: str | None = None,
    ) -> bool:
        self.arrs = arrs
        self.dry_run = dry_run
        self.import_wait_mode = import_wait_mode
        return True


class TestRunSingleSelection:
    """What `run single`'s flags ask the run for: the arrs, the dry run and the wait mode.

    `run_arrs` is faked out, since a real run would go on to the arrs. An old id
    flag or an unknown wait mode is a usage error, and nothing runs.
    """

    @pytest.fixture
    def recorder(self, monkeypatch: pytest.MonkeyPatch) -> _RunArrsRecorder:
        recorder = _RunArrsRecorder()
        monkeypatch.setattr("pearlarr.bootstrap.run_arrs", recorder)
        return recorder

    @pytest.mark.parametrize(
        ("flags", "arrs"),
        [
            pytest.param([], [(Arr.RADARR, None), (Arr.SONARR, None)], id="no-flag"),
            pytest.param(["--sonarr"], [(Arr.SONARR, None)], id="sonarr"),
            pytest.param(["--radarr"], [(Arr.RADARR, None)], id="radarr"),
            pytest.param(["--tmdb-id", "42"], [(Arr.RADARR, 42)], id="tmdb-id"),
            pytest.param(["--tvdb-id", "7"], [(Arr.SONARR, 7)], id="tvdb-id"),
        ],
    )
    def test_the_flags_select_the_arrs(
        self,
        recorder: _RunArrsRecorder,
        flags: list[str],
        arrs: list[tuple[Arr, int | None]],
    ) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["run", "single", *flags])
        assert result.exit_code == 0
        assert recorder.arrs == arrs

    def test_the_wait_mode_flag_reaches_the_run(self, recorder: _RunArrsRecorder) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["run", "single", "--import-wait-mode", "off"])
        assert result.exit_code == 0
        assert recorder.import_wait_mode is ImportWaitMode.OFF

    def test_the_dry_run_flag_reaches_the_run(self, recorder: _RunArrsRecorder) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["run", "single", "--dry-run"])
        assert result.exit_code == 0
        assert recorder.dry_run is True

    @pytest.mark.parametrize("flag", ["--movie-id", "--series-id"])
    def test_the_old_id_flags_are_usage_errors(self, recorder: _RunArrsRecorder, flag: str) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["run", "single", flag, "1"])
        assert result.exit_code == 2
        assert recorder.arrs is None

    def test_hybrid_is_not_a_wait_mode(self, recorder: _RunArrsRecorder) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["run", "single", "--import-wait-mode", "hybrid"])
        assert result.exit_code == 2
        assert recorder.arrs is None


def _config_with(*, sonarr: bool = False, radarr: bool = False) -> AppConfig:
    """An in-memory config with the requested arrs' connection pairs filled in."""

    data: dict[str, object] = {}
    if sonarr:
        data["sonarr"] = {"url": "http://sonarr:8989", "api_key": "k"}
    if radarr:
        data["radarr"] = {"url": "http://radarr:7878", "api_key": "k"}
    return AppConfig.model_validate(data)


class TestConfiguredArrs:
    """Unconfigured arrs: implicit selections skip them, explicit ones refuse."""

    def test_implicit_selection_skips_the_unconfigured_arr(self) -> None:
        recording = install_recording_hub()
        kept = configured_arrs(
            [ArrTarget(Arr.RADARR), ArrTarget(Arr.SONARR)],
            _config_with(sonarr=True),
            explicit=False,
            config_path="config.yml",
        )
        assert kept == [(Arr.SONARR, None)]
        # The note is a first-party INFO Diagnostic on the hub: a Sonarr-only
        # setup is normal, not an error. The message is FLAT (the live console
        # indents it by its position inside the open boot scope). The arr name
        # is capitalized prose, not a lowercase config key.
        (skip,) = recording.of_type(Diagnostic)
        assert skip.severity is Severity.INFO
        assert skip.message == "Radarr not configured - not run"
        assert skip.origin == LOG_NAME
        assert not skip.file_only

    def test_a_half_configured_arr_warns_by_name(self) -> None:
        recording = install_recording_hub()
        config = AppConfig.model_validate(
            {"sonarr": {"url": "http://sonarr:8989", "api_key": "k"}, "radarr": {"url": "http://radarr:7878"}},
        )
        kept = configured_arrs(
            [ArrTarget(Arr.RADARR), ArrTarget(Arr.SONARR)],
            config,
            explicit=False,
            config_path="config.yml",
        )
        assert kept == [(Arr.SONARR, None)]
        # url XOR api_key is almost certainly an accident: the skip must be loud
        # and name the missing half, not read like an intentional single-arr setup.
        # Dotted keys stay lowercase. The prose subject is capitalized.
        (warning,) = recording.of_type(Diagnostic)
        assert warning.severity is Severity.WARNING
        assert warning.message == "radarr.url is set but radarr.api_key is not - Radarr is not run"

    @pytest.mark.parametrize(
        ("radarr", "flags", "missing"),
        [
            pytest.param("", ["--radarr"], "radarr.url and radarr.api_key", id="flag"),
            pytest.param("", ["--tmdb-id", "42"], "radarr.url and radarr.api_key", id="id"),
            pytest.param(
                "radarr:\n  url: http://radarr.invalid\n", ["--radarr"], "radarr.api_key", id="half-configured"
            ),
        ],
    )
    def test_explicit_selection_of_an_unconfigured_arr_refuses(
        self, radarr: str, flags: list[str], missing: str
    ) -> None:
        # A Sonarr setup asked for Radarr: a config mistake, so nothing runs,
        # not even the configured Sonarr (`invoke_offline` fails on its request).
        config = write_current_config("sonarr:\n  url: http://sonarr.invalid\n  api_key: k\n" + radarr)

        result = invoke_offline("run", "single", *flags)

        assert result.exit_code == 1
        assert plain_lines(result.stdout)[-1] == (
            f"ERROR [Pearlarr] Radarr was selected but is not configured - set {missing} in {config} during=boot"
        )

    def test_nothing_configured_reports_and_refuses(self) -> None:
        # The refusal comes before the mapping sources are fetched: a run with
        # nothing to do never downloads them (`invoke_offline` fails on any request).
        config = write_current_config()

        result = invoke_offline("run", "single")

        assert result.exit_code == 1
        assert plain_lines(result.stdout)[-3:] == [*SKIP_NOTES, nothing_configured_line(config)]

    def test_fully_configured_passes_through_unchanged(self) -> None:
        recording = install_recording_hub()
        arrs: list[ArrTarget] = [ArrTarget(Arr.RADARR), ArrTarget(Arr.SONARR, 7)]
        kept = configured_arrs(arrs, _config_with(sonarr=True, radarr=True), explicit=True, config_path="config.yml")
        assert kept == arrs
        assert recording.of_type(Diagnostic) == []


# Mapping stanza shared by the runnable-config helpers: disabled sources keep
# the resolver off the network, so a run gets past the shared-deps stage and
# into the per-arr loop without any I/O.
_NO_MAPPINGS = "mappings:\n  anime_ids: false\n  anime_lists: false\n  anibridge: false\n"


def _write_runnable_config() -> None:
    """A config with Sonarr configured and every mapping source disabled."""

    write_data_dir_config("sonarr:\n  url: http://sonarr:8989\n  api_key: k\n" + _NO_MAPPINGS)


def _write_config_fetching_anime_ids() -> None:
    """A current config with Sonarr configured and the anime ids file as the one mapping source on."""

    write_current_config(
        "sonarr:\n  url: http://sonarr.invalid\n  api_key: k\nmappings:\n  anime_lists: false\n  anibridge: false\n"
    )


class TestRunFailuresAreCleanAndNonzero:
    """Every failed arr run returns False (exit 1) with a one-liner, not a traceback."""

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            pytest.param("qbit", "qBittorrent connection failed", id="qbit-connection"),
            pytest.param(
                "unreachable",
                # The error's message carries the address that was tried.
                "Sonarr run failed - Could not reach Sonarr at http://sonarr:8989 "
                "(request failed (ConnectError)) - check sonarr.url",
                id="arr-unreachable",
            ),
            pytest.param("unauthorized", "Sonarr rejected the API key - check sonarr.api_key", id="arr-unauthorized"),
            pytest.param(
                "contract",
                # The library answered but validated to nothing: the one-line
                # contract handler, never the traceback handler.
                "Sonarr run failed - none of the 3 SonarrSeries records validated",
                id="arr-contract",
            ),
        ],
    )
    def test_a_failed_arr_run_reports_cleanly_and_returns_false(
        self,
        error: str,
        expected: str,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from pearlarr.arr_http import ArrAuthError, ArrUnreachableError
        from pearlarr.arr_run_services import ArrRunDeps, QbitConnectionError
        from pearlarr.boundary import BoundaryContractError

        exceptions: dict[str, Exception] = {
            "qbit": QbitConnectionError("qBittorrent connection failed - check the host and credentials"),
            "unreachable": ArrUnreachableError(
                "Could not reach Sonarr at http://sonarr:8989 (request failed (ConnectError))",
            ),
            "unauthorized": ArrAuthError("Sonarr at http://sonarr:8989 rejected the API key (status code 401)"),
            "contract": BoundaryContractError(
                "none of the 3 SonarrSeries records validated. Refusing to treat it as empty",
            ),
        }

        def fail_build(*args: object, **kwargs: object) -> NoReturn:
            raise exceptions[error]

        monkeypatch.setattr(ArrRunDeps, "build", fail_build)
        _write_runnable_config()

        assert run_single() is False
        out = capsys.readouterr().out
        assert expected in out
        assert "Traceback" not in out

    def test_malformed_yaml_fails_the_run_cleanly(self, capsys: pytest.CaptureFixture[str]) -> None:
        # The syntax error sits on the credential line. The report gives the problem and where it is from the
        # error's parts, never the error's own text, which quotes the line and so the api key.
        config = write_data_dir_config('sonarr:\n  api_key: "hunter2\n')

        assert run_single() is False
        out = capsys.readouterr().out
        assert (
            f"ERROR [Pearlarr] Unreadable YAML in {config} (while scanning a quoted scalar, found unexpected end of "
            "stream at line 3, column 1) - fix the file and re-run - skipping this run during=boot"
        ) in plain_lines(out)
        assert "hunter2" not in out
        assert "Traceback" not in out

    def test_a_mapping_source_failure_fails_the_run(self, capsys: pytest.CaptureFixture[str]) -> None:
        # A cached anime ids file that won't parse: still fresh, so nothing is
        # downloaded, and reading it fails.
        _write_config_fetching_anime_ids()
        Path(resolve_paths().data_dir, "anime_ids.json").write_text("{not json", encoding="utf-8")

        assert run_single() is False
        assert "ERROR [Pearlarr] Could not fetch/parse the mapping sources - skipping this run during=boot" in (
            plain_lines(capsys.readouterr().out)
        )

    def test_a_mapping_download_network_failure_reports_cleanly(self, capsys: pytest.CaptureFixture[str]) -> None:
        # A brand-new user with no network hits the first-ever source download,
        # which has no cached copy to fall back on. That must surface as one line
        # with a hint, not a traceback.
        _write_config_fetching_anime_ids()

        with respx.mock() as router:
            router.route().mock(side_effect=httpx.ConnectError("no network"))
            assert run_single() is False

        assert plain_lines(capsys.readouterr().out)[-1] == (
            "ERROR [Pearlarr] Could not download the mapping sources (download failed: ConnectError) "
            "- check your network connection - skipping this run during=boot"
        )

    def test_an_invalid_config_fails_the_run_listing_the_keys(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        write_data_dir_config("sonar:\n  url: x\n")

        assert run_single() is False
        out = capsys.readouterr().out
        assert "Invalid configuration" in out
        assert "sonar" in out


class TestMissingConfigExitsNonzero:
    """A virgin data dir: exit 1 with the template written, never a silent retry, in both run modes."""

    def test_run_single_writes_the_template_and_exits_one(self) -> None:
        result = CliRunner().invoke(pearlarr_cli, ["run", "single"])
        assert result.exit_code == 1

        config = Path(resolve_paths().config_file)
        assert config.read_text(encoding="utf-8") == starter_text()
        assert "a template was written" in result.output
        # This handler exits now. The skip-and-retry wording belongs to the others.
        assert "skipping this run" not in result.output

    def test_bare_pearlarr_runs_scheduled_mode_and_exits_one(self) -> None:
        # No subcommand is the scheduled loop. A missing config stops it at once
        # instead of sleeping on a template nobody has filled in.
        result = invoke_offline()

        assert result.exit_code == 1
        assert plain_lines(result.stdout)[0] == "INFO [run] scheduled run started number=1"
        assert Path(resolve_paths().config_file).read_text(encoding="utf-8") == starter_text()


class TestRunLockContention:
    """A second run against the same data dir warns once and exits 1."""

    def test_a_run_skips_while_another_holds_the_lock(self) -> None:
        # It stops before the config read: none exists here, and none is written.
        data_dir = resolve_paths().data_dir

        with single_instance_lock(data_dir) as held:
            assert held
            result = invoke_offline("run", "single")

        assert result.exit_code == 1
        assert plain_lines(result.stdout) == [
            f"WARNING [Pearlarr] Another Pearlarr run is active in {data_dir} - skipping this run"
        ]
        assert not os.path.exists(resolve_paths().config_file)
