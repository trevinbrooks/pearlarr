# pyright: strict
"""Tests for the scopes a run has open, worked out from the events it sends.

A renderer isn't told where a run is. It hands each event to `OpenScopes` and reads what is open after it. Each test
walks a run's events in the order a run sends them and compares what is open after each one. What the renderers make
of it is in their own tests: where a console note lands in `tests/test_output_rich_renderer.py`, and the place a log
line names in `tests/test_output_line_renderers.py`.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Final

import pytest

from pearlarr.config import Arr
from pearlarr.log import LOG_NAME
from pearlarr.output import (
    ArrRunFinished,
    BootReady,
    BootStepFinished,
    BootStepStarted,
    Diagnostic,
    Event,
    ItemStarted,
    OpenScope,
    OpenScopes,
    PearlarrStarted,
    ScanFinished,
    ScheduledRunStarted,
    ScopeClosed,
    ScopeId,
    ScopeKind,
    ScopeOpened,
    Severity,
    WaitFinished,
    WaitKind,
    WaitStarted,
)
from pearlarr.wait_types import OutcomeKind

from .scan_goldens import CHECKING_FULL, ITEM_STARTED_SONARR, SCAN_STARTED_SONARR, SUMMARY_MINIMAL

_BOOT_ID = ScopeId(ScopeKind.BOOT, 1)
_STEP_ID = ScopeId(ScopeKind.BOOT_STEP, 2)
_TITLE_ID = ScopeId(ScopeKind.TITLE, 3)
_WAIT_ID = ScopeId(ScopeKind.WAIT, 4)

# The scopes a run opens. An arr run and an item are opened by the scan's own events, which carry no scope id.
_BOOT = OpenScope(ScopeKind.BOOT, "boot", _BOOT_ID)
_STEP = OpenScope(ScopeKind.BOOT_STEP, "Fetching Sonarr library", _STEP_ID)
_SONARR = OpenScope(ScopeKind.ARR_RUN, "sonarr", None)
_ITEM = OpenScope(ScopeKind.ITEM, "[2/3] Frieren: Beyond Journey's End", None)
_NEXT_ITEM = OpenScope(ScopeKind.ITEM, "[3/3] Dungeon Meshi", None)
_TITLE = OpenScope(ScopeKind.TITLE, "Frieren", _TITLE_ID)
_WAIT = OpenScope(ScopeKind.WAIT, "wait", _WAIT_ID)

_BOOT_OPENS = ScopeOpened(scope=_BOOT_ID, label="boot")
_STEP_STARTS = BootStepStarted(scope=_STEP_ID, label="Fetching Sonarr library")
_BOOT_CLOSES = ScopeClosed(scope=_BOOT_ID)
_TITLE_OPENS = ScopeOpened(scope=_TITLE_ID, label="Frieren")
_ARR_RUN_ENDS = ArrRunFinished(arr=Arr.SONARR)


def _step_finishes(outcome: OutcomeKind) -> BootStepFinished:
    return BootStepFinished(
        scope=_STEP_ID, label="Fetching Sonarr library", outcome=outcome, detail=None, elapsed_s=1.84
    )


type _Walk = Sequence[tuple[Event, tuple[OpenScope, ...]]]

# One arr's run from its boot to its end.
_A_RUN: Final[_Walk] = (
    (_BOOT_OPENS, (_BOOT,)),
    (_STEP_STARTS, (_BOOT, _STEP)),
    (_step_finishes(OutcomeKind.IMPORTED), (_BOOT,)),
    (BootReady(elapsed_s=1.84), (_BOOT,)),
    (_BOOT_CLOSES, ()),
    (SCAN_STARTED_SONARR, (_SONARR,)),
    (ITEM_STARTED_SONARR, (_SONARR, _ITEM)),
    (_TITLE_OPENS, (_SONARR, _ITEM, _TITLE)),
    (replace(CHECKING_FULL, scope=_TITLE_ID), (_SONARR, _ITEM, _TITLE)),
    (ScopeClosed(scope=_TITLE_ID), (_SONARR, _ITEM)),
    # Nothing closes an item but the next one starting, or the scan ending.
    (ItemStarted(arr=Arr.SONARR, index=3, total=3, title="Dungeon Meshi"), (_SONARR, _NEXT_ITEM)),
    (ScanFinished(arr=Arr.SONARR), (_SONARR,)),
    (SUMMARY_MINIMAL, (_SONARR,)),
    (ScopeOpened(scope=_WAIT_ID, label="wait"), (_SONARR, _WAIT)),
    (WaitStarted(total=3, progress_line_s=300.0, kind=WaitKind.BLOCKING, scope=_WAIT_ID), (_SONARR, _WAIT)),
    (
        WaitFinished(
            imported=3, left=0, failed=0, elapsed_s=412.0, in_progress=0, kind=WaitKind.BLOCKING, scope=_WAIT_ID
        ),
        (_SONARR, _WAIT),
    ),
    (ScopeClosed(scope=_WAIT_ID), (_SONARR,)),
    (_ARR_RUN_ENDS, ()),
)

# An arr run that fails says it ended before its error is reported, whatever it had open.
_A_RUN_THAT_FAILS_IN_A_TITLE: Final[_Walk] = (
    (SCAN_STARTED_SONARR, (_SONARR,)),
    (ITEM_STARTED_SONARR, (_SONARR, _ITEM)),
    (_TITLE_OPENS, (_SONARR, _ITEM, _TITLE)),
    (_ARR_RUN_ENDS, ()),
)

_A_RUN_THAT_FAILS_IN_ITS_BOOT: Final[_Walk] = (
    (_BOOT_OPENS, (_BOOT,)),
    (_STEP_STARTS, (_BOOT, _STEP)),
    (_step_finishes(OutcomeKind.FAILED), (_BOOT,)),
    (_ARR_RUN_ENDS, ()),
    (
        Diagnostic(
            severity=Severity.ERROR,
            message="Sonarr rejected the API key - check sonarr.api_key in your config",
            origin=LOG_NAME,
        ),
        (),
    ),
    # The boot's own close comes last, with the boot already closed.
    (_BOOT_CLOSES, ()),
)


def _open_after_each(events: Sequence[Event]) -> list[tuple[Event, tuple[OpenScope, ...]]]:
    """Each of `events` beside the scopes open once it has been handed over, outermost first."""

    open_scopes = OpenScopes()
    walked: list[tuple[Event, tuple[OpenScope, ...]]] = []
    for event in events:
        open_scopes.apply(event)
        walked.append((event, open_scopes.scopes()))
    return walked


@pytest.mark.parametrize(
    "walk",
    [
        pytest.param(_A_RUN, id="a-run"),
        pytest.param(_A_RUN_THAT_FAILS_IN_A_TITLE, id="a-run-that-fails-in-a-title"),
        pytest.param(_A_RUN_THAT_FAILS_IN_ITS_BOOT, id="a-run-that-fails-in-its-boot"),
    ],
)
def test_each_event_of_a_run_leaves_its_scopes_open(walk: _Walk) -> None:
    assert _open_after_each([event for event, _ in walk]) == list(walk)


@pytest.mark.parametrize(
    "start",
    [
        pytest.param(PearlarrStarted(version="v1.6.3", data_dir="/data"), id="a-run"),
        pytest.param(ScheduledRunStarted(number=2), id="a-scheduled-run"),
    ],
)
def test_a_runs_start_closes_whatever_the_last_run_left_open(start: Event) -> None:
    events = (SCAN_STARTED_SONARR, ITEM_STARTED_SONARR, _TITLE_OPENS, start)

    assert _open_after_each(events)[-1] == (start, ())
