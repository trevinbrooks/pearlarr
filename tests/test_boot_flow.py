# pyright: strict
"""Tests for the boot flow: the events the start of a run sends.

A run says it started, does each piece of startup work as a step, and ends the boot before an arr's scan prints
anything. A run over two arrs has a boot for each. Each test drives the flow with the calls a run makes and compares
the events it sends. How they print is in `tests/test_output_line_renderers.py` and
`tests/test_output_boot_region.py`, and what a step sends on its own is in `tests/test_output_scopes.py`.
"""

import logging
from importlib.metadata import version
from pathlib import Path

import httpx
import pytest

from pearlarr.arr_run_services import ArrRunDeps
from pearlarr.boot_flow import BootFlow
from pearlarr.config import Arr
from pearlarr.output import (
    BootReady,
    BootStepFinished,
    BootStepStarted,
    PearlarrStarted,
    ScopeClosed,
    ScopeId,
    ScopeKind,
    ScopeOpened,
    hub_error,
    hub_warn,
)
from pearlarr.wait_types import OutcomeKind

from .builders import make_config, make_resolver
from .fakes import FakeClock, RecordingHub, install_recording_hub, numbered_scopes

_STARTED = PearlarrStarted(version=f"v{version('pearlarr')}", data_dir="/data/dir")

# `numbered_scopes` numbers a test's scopes in the order they open: the boot is 1 and its first step is 2.
_BOOT_1 = ScopeId(ScopeKind.BOOT, 1)
_STEP_2 = ScopeId(ScopeKind.BOOT_STEP, 2)
_STEP_3 = ScopeId(ScopeKind.BOOT_STEP, 3)
_BOOT_3 = ScopeId(ScopeKind.BOOT, 3)
_STEP_4 = ScopeId(ScopeKind.BOOT_STEP, 4)


def _flow() -> tuple[BootFlow, RecordingHub, FakeClock]:
    """A boot flow for a run in `/data/dir`, the hub that records what it sends, and its clock."""

    recording = install_recording_hub()
    clock = FakeClock()
    return BootFlow("/data/dir", clock=clock), recording, clock


class TestABoot:
    """The run's start, then each step inside the boot's scope, then how long the steps took as the scope closes."""

    def test_the_boot_opens_as_the_run_starts_before_any_step(self) -> None:
        # A run builds its web client between its start and its first step. A line written then belongs to the boot.
        flow, recording, _ = _flow()

        flow.banner()

        assert numbered_scopes(recording.events) == [_STARTED, ScopeOpened(scope=_BOOT_1, label="boot")]

    def test_a_boot_sends_the_runs_start_then_its_steps_then_ready(self) -> None:
        flow, recording, clock = _flow()

        flow.banner()
        clock.tick(2.0)  # imports, which the ready line doesn't count
        with flow.step("Reading config") as step:
            clock.tick(0.5)
            step.note("config.yml")
        with flow.step("Connecting to qBittorrent") as step:
            clock.tick(0.25)
            step.warn("not configured - dry run")
        flow.end_boot()

        assert numbered_scopes(recording.events) == [
            _STARTED,
            ScopeOpened(scope=_BOOT_1, label="boot"),
            BootStepStarted(scope=_STEP_2, label="Reading config"),
            BootStepFinished(
                scope=_STEP_2, label="Reading config", outcome=OutcomeKind.IMPORTED, detail="config.yml", elapsed_s=0.5
            ),
            BootStepStarted(scope=_STEP_3, label="Connecting to qBittorrent"),
            BootStepFinished(
                scope=_STEP_3,
                label="Connecting to qBittorrent",
                outcome=OutcomeKind.LEFT,
                detail="not configured - dry run",
                elapsed_s=0.25,
            ),
            BootReady(elapsed_s=0.75),
            ScopeClosed(scope=_BOOT_1),
        ]

    def test_the_next_arrs_first_step_starts_a_boot_of_its_own(self) -> None:
        flow, recording, clock = _flow()

        flow.banner()
        with flow.step("Fetching Radarr library"):
            clock.tick(0.5)
        flow.end_boot()
        clock.tick(60.0)  # Radarr's scan
        with flow.step("Fetching Sonarr library"):
            clock.tick(0.25)
        flow.end_boot()

        assert numbered_scopes(recording.events) == [
            _STARTED,
            ScopeOpened(scope=_BOOT_1, label="boot"),
            BootStepStarted(scope=_STEP_2, label="Fetching Radarr library"),
            BootStepFinished(
                scope=_STEP_2, label="Fetching Radarr library", outcome=OutcomeKind.IMPORTED, detail=None, elapsed_s=0.5
            ),
            BootReady(elapsed_s=0.5),
            ScopeClosed(scope=_BOOT_1),
            ScopeOpened(scope=_BOOT_3, label="boot"),
            BootStepStarted(scope=_STEP_4, label="Fetching Sonarr library"),
            BootStepFinished(
                scope=_STEP_4,
                label="Fetching Sonarr library",
                outcome=OutcomeKind.IMPORTED,
                detail=None,
                elapsed_s=0.25,
            ),
            BootReady(elapsed_s=0.25),
            ScopeClosed(scope=_BOOT_3),
        ]

    def test_ending_a_boot_that_already_ended_sends_nothing(self) -> None:
        # The run loop ends the boot before the scan. The arr run's `finally` ends it again, and then the run's does.
        flow, recording, clock = _flow()
        flow.banner()
        with flow.step("Reading config"):
            clock.tick(0.5)
        flow.end_boot()
        sent = list(recording.events)

        flow.end_boot()
        flow.close()

        assert recording.events == sent


class TestWhatWithholdsReady:
    """Ready isn't said after a step that raised, or after an error reported since the boot's first step."""

    @pytest.mark.parametrize("error", [ValueError("bad config"), KeyboardInterrupt()], ids=["an-error", "ctrl-c"])
    def test_a_step_that_raises_finishes_failed_and_its_error_goes_on(self, error: BaseException) -> None:
        flow, recording, clock = _flow()

        flow.banner()
        with pytest.raises(type(error)), flow.step("Reading config"):
            clock.tick(0.5)
            raise error
        flow.close()  # the run's `finally`

        assert numbered_scopes(recording.events) == [
            _STARTED,
            ScopeOpened(scope=_BOOT_1, label="boot"),
            BootStepStarted(scope=_STEP_2, label="Reading config"),
            BootStepFinished(
                scope=_STEP_2, label="Reading config", outcome=OutcomeKind.FAILED, detail=None, elapsed_s=0.5
            ),
            ScopeClosed(scope=_BOOT_1),
        ]

    def test_an_error_reported_during_the_boot_withholds_ready(self) -> None:
        flow, recording, clock = _flow()

        flow.banner()
        with flow.step("Reading config"):
            clock.tick(0.5)
        hub_error("Radarr was selected but is not configured - set radarr.url in /data/dir/config.yml")
        flow.end_boot()

        assert recording.of_type(BootReady) == []

    def test_a_warning_during_the_boot_doesnt_withhold_ready(self) -> None:
        flow, recording, clock = _flow()

        flow.banner()
        with flow.step("Reading config"):
            clock.tick(0.5)
        hub_warn("Config file /data/dir/config.yml is readable by other users and holds API keys")
        flow.end_boot()

        assert recording.of_type(BootReady) == [BootReady(elapsed_s=0.5)]

    def test_an_error_from_an_earlier_run_doesnt_withhold_ready(self) -> None:
        # A scheduled process counts its errors for as long as it lives. A boot reads the count from its first step on.
        flow, recording, clock = _flow()
        hub_error("Sonarr run failed - connection refused - check sonarr.url in your config")

        flow.banner()
        with flow.step("Reading config"):
            clock.tick(0.5)
        flow.end_boot()

        assert recording.of_type(BootReady) == [BootReady(elapsed_s=0.5)]

    def test_a_failed_boot_doesnt_withhold_the_next_arrs_ready(self) -> None:
        # Radarr can't be reached: its step fails, the run reports that, ends the boot and goes on to Sonarr.
        flow, recording, clock = _flow()

        flow.banner()
        with pytest.raises(ConnectionError), flow.step("Fetching Radarr library"):
            raise ConnectionError("connection refused")
        hub_error("Radarr run failed - connection refused - check radarr.url in your config")
        flow.end_boot()
        with flow.step("Fetching Sonarr library"):
            clock.tick(0.25)
        flow.end_boot()

        assert recording.of_type(BootReady) == [BootReady(elapsed_s=0.25)]


class TestTheStepsAnArrRunAdds:
    """Each arr run connects to qBittorrent and opens the cache as steps of its boot."""

    def test_with_no_qbittorrent_configured_its_step_warns_that_the_run_is_a_dry_run(self, tmp_path: Path) -> None:
        flow, recording, _ = _flow()

        with httpx.Client() as web:
            deps = ArrRunDeps.build(
                Arr.SONARR,
                cache=str(tmp_path / "cache.db"),
                logger=logging.getLogger("boot-flow-qbit"),
                resolver=make_resolver(),
                app_config=make_config(),
                web=web,
                boot=flow,
            )
        deps.close()

        assert deps.qbit is None
        assert numbered_scopes(recording.events) == [
            ScopeOpened(scope=_BOOT_1, label="boot"),
            BootStepStarted(scope=_STEP_2, label="Connecting to qBittorrent"),
            BootStepFinished(
                scope=_STEP_2,
                label="Connecting to qBittorrent",
                outcome=OutcomeKind.LEFT,
                detail="not configured - dry run",
                elapsed_s=0.0,
            ),
            BootStepStarted(scope=_STEP_3, label="Opening cache"),
            BootStepFinished(
                scope=_STEP_3, label="Opening cache", outcome=OutcomeKind.IMPORTED, detail=None, elapsed_s=0.0
            ),
        ]
