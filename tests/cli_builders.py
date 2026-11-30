# pyright: strict
"""Builders for the CLI tests: configs where a run reads them, the CLI run offline, and the lines a run prints."""

import os
import re
import sys
import time
from pathlib import Path
from typing import NoReturn

import httpx
import pytest
import respx
from typer.testing import CliRunner, Result

from pearlarr.cli import pearlarr_cli
from pearlarr.config import template_path
from pearlarr.config_migrations import CONFIG_VERSION
from pearlarr.paths import resolve_paths


def starter_text() -> str:
    """What a user's starter copy holds: the template minus its generated-file banner."""

    template = Path(template_path()).read_text(encoding="utf-8")
    return "".join(line for line in template.splitlines(keepends=True) if not line.startswith("# GENERATED"))


def write_data_dir_config(body: str) -> Path:
    """Write `body` as the config in the test's data dir, where `resolve_paths` looks for it, and give its path.

    The file is owner-only, so a run adds no loose-permissions warning of its own.
    """

    paths = resolve_paths()
    os.makedirs(paths.data_dir)
    config = Path(paths.config_file)
    config.write_text(body, encoding="utf-8")
    config.chmod(0o600)
    return config


def write_current_config(body: str = "") -> Path:
    """`body` as a current-schema config, so a run adds no migration line of its own."""

    return write_data_dir_config(f"config_version: {CONFIG_VERSION}\n{body}")


_TIMESTAMP = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ")


def plain_lines(text: str) -> list[str]:
    """A run's plain console or log file lines, without the timestamp each one starts with."""

    return [_TIMESTAMP.sub("", line) for line in text.splitlines()]


# The notes a run that asked for both arrs prints when neither is configured.
SKIP_NOTES = [
    "INFO [Pearlarr] Radarr not configured - not run during=boot",
    "INFO [Pearlarr] Sonarr not configured - not run during=boot",
]


def nothing_configured_line(config: Path) -> str:
    """The plain line a run refuses with when `config` configures neither arr."""

    return (
        "ERROR [Pearlarr] Neither sonarr nor radarr is configured - set sonarr.url and sonarr.api_key, "
        f"or radarr.url and radarr.api_key, in {config} during=boot"
    )


def invoke_offline(*args: str) -> Result:
    """Invoke the CLI with every httpx request refused, failing the test if one was made.

    A run that gets past where it should stop then fails here instead of reaching the network. Only
    qBittorrent's client uses requests instead, and no config here gives it credentials.
    """

    with respx.mock(assert_all_called=False) as router:
        web = router.route().mock(side_effect=httpx.ConnectError("refused by the test"))
        result = CliRunner().invoke(pearlarr_cli, list(args))
    assert not web.called
    return result


class _StopScheduledLoop(Exception):
    """Ends `run scheduled`'s endless loop from its faked sleep."""


def run_scheduled_once(
    monkeypatch: pytest.MonkeyPatch, *args: str, schedule_time: str | None = None
) -> tuple[Result, list[float]]:
    """`pearlarr run scheduled` through its first run, offline, and the seconds it then went to sleep for.

    `schedule_time` is the SCHEDULE_TIME the loop sees (None leaves it unset). The faked sleep ends the loop.
    """

    if schedule_time is None:
        monkeypatch.delenv("SCHEDULE_TIME", raising=False)
    else:
        monkeypatch.setenv("SCHEDULE_TIME", schedule_time)
    slept: list[float] = []

    def sleep(seconds: float) -> NoReturn:
        slept.append(seconds)
        raise _StopScheduledLoop

    monkeypatch.setattr(time, "sleep", sleep)
    result = invoke_offline("run", "scheduled", *args)
    assert isinstance(result.exception, _StopScheduledLoop)
    return result, slept


# chmod can't produce a read-only DIRECTORY or an unreadable file on Windows
# (only the file read-only attribute binds), so these scenarios need POSIX.
needs_posix_permissions = pytest.mark.skipif(
    sys.platform == "win32",
    reason="chmod-based access denial does not bind on Windows",
)
