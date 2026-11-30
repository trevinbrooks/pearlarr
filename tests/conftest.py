# pyright: strict
"""Shared pytest fixtures.

Kept deliberately small: fixtures land here as the migration consumes them, so
they're shaped by real use rather than guessed up front. The first is the
isolated logger that replaces the single process-global `builders.make_logger`.
"""

import ipaddress
import logging
import os
import signal
import socket
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import httpx
import pytest

from pearlarr.env_registry import ENV_CONFIG_DELIMITER, ENV_CONFIG_PREFIX
from pearlarr.log import LOG_NAME
from pearlarr.mapping_store import MappingStore
from pearlarr.output import uninstall_bridge, uninstall_hub
from pearlarr.paths import DATA_DIR_ENV

from .builders import make_logger


@pytest.fixture(autouse=True)
def close_leaked_handles(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Close the sqlite stores, httpx clients, and file log handlers a test leaves open.

    Two GC-timed `ResourceWarning` sources that `filterwarnings=["error"]`
    would otherwise turn into failures at a nondeterministic later moment (whoever
    is running when the GC finalizes the object):

    * `MappingStore`: `make_run_deps` / `make_sonarr_sync` build a real
      `MappingResolver` whose `:memory:` store the tests can't close in the
      builder (they query `deps.mappings` after construction). Wrapping the
      `open` factory registers every store regardless of construction path.
      `close()` is idempotent, so stores that already close themselves are fine.
    * The file handler `setup_logger` attaches to the `"Pearlarr"`
      logger (only the e2e smoke drives the real logging path). Left open, its
      file handle leaks.

    `httpx.Client` is the same leak class minus the warning (httpx doesn't warn
    on GC): builders and test bodies construct ad-hoc clients (respx-mocked or
    never driven) with no owner to close them. Wrapping `__init__` registers
    every client a test constructs. Module-lifetime clients predate the
    function-scoped wrap and are left alone. `close()` is idempotent, so clients
    a test already context-manages are unaffected.

    The process-global `"Pearlarr"` logger is also fully reset (all handlers
    removed, level back to NOTSET): a test that ran `setup_logger` /
    `apply_log_level` would otherwise leak a console handler bound to its own
    captured stdout and a raised level into whichever test runs next under
    randomized ordering. The output hub gets the same treatment: a test that
    installed the hub/bridge (the cli run commands do) would otherwise leave the
    bridge on the ROOT logger, echoing every later test's third-party warnings.
    `setup_logger`/`apply_log_level` also open the ROOT logger's level (the
    bridge's gate). It is restored to the stdlib WARNING default here.
    """

    opened: list[MappingStore] = []
    real_open = MappingStore.open

    def tracking_open(path: str) -> MappingStore:
        store = real_open(path)
        opened.append(store)
        return store

    clients: list[httpx.Client] = []
    real_client_init = httpx.Client.__init__

    def tracking_client_init(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        real_client_init(self, *args, **kwargs)
        clients.append(self)

    monkeypatch.setattr(MappingStore, "open", tracking_open)
    monkeypatch.setattr(httpx.Client, "__init__", tracking_client_init)
    yield
    for client in clients:
        client.close()
    for store in opened:
        store.close()
    uninstall_bridge()
    uninstall_hub()
    app_logger = logging.getLogger("Pearlarr")
    for handler in list(app_logger.handlers):
        handler.close()
        app_logger.removeHandler(handler)
    app_logger.setLevel(logging.NOTSET)
    logging.getLogger().setLevel(logging.WARNING)


type _SignalHandler = Callable[[int, FrameType | None], object] | int | None


@pytest.fixture(autouse=True)
def keep_sigterm_disposition(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop the run commands' SIGTERM registration, so no test re-points the pytest process's handler.

    Other signals pass through. A test pinning the registration patches over this.
    """

    real_signal = signal.signal

    def register(signalnum: int, handler: _SignalHandler) -> _SignalHandler:
        if signalnum == signal.SIGTERM:
            return signal.getsignal(signal.SIGTERM)
        return real_signal(signalnum, handler)

    monkeypatch.setattr(signal, "signal", register)


@pytest.fixture(autouse=True)
def refuse_long_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any real `time.sleep` of a second or more, so a wait a test forgot to stub fails instead of hanging.

    Shorter sleeps pass through. A test that patches `time.sleep` itself patches over this.
    """

    real_sleep = time.sleep

    def sleep(seconds: float) -> None:
        if seconds >= 1:
            pytest.fail(f"a real {seconds:g}s sleep: the test reached a wait it didn't stub")
        real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", sleep)


def _names_this_machine(host: object) -> bool:
    """Whether a lookup's host is this machine: no host, `localhost`, or a loopback address."""

    if host is None:
        return True
    name = host.decode() if isinstance(host, bytes) else str(host)
    if name in {"", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _refusing_other_machines[**P, R](lookup: Callable[P, R]) -> Callable[P, R]:
    """`lookup`, failing the test when its host is another machine."""

    def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
        host = args[0] if args else kwargs.get("host")
        if not _names_this_machine(host):
            pytest.fail(f"a real lookup of {host!r}: the test reached the network")
        return lookup(*args, **kwargs)

    return guarded


@pytest.fixture(autouse=True)
def refuse_the_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that looks up another machine, so a run that gets past its fakes fails instead of sending a request.

    Every client here (httpx, and requests under qBittorrent's) looks its host up first, an address included.
    This machine's own names pass through.
    """

    monkeypatch.setattr(socket, "getaddrinfo", _refusing_other_machines(socket.getaddrinfo))


@pytest.fixture(autouse=True)
def isolate_data_dir(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point `PEARLARR_DATA_DIR` at a per-test tmp dir for every test.

    A backstop: `resolve_paths()` is read at runtime across `cli.py` and
    `mappings.py`, and `test_cli_cache` does destructive cache ops keyed off it - one
    forgotten `setenv` would touch the developer's real data dir. Tests that set
    the env themselves still override this default. `@pytest.mark.real_data_dir`
    opts fully out (`test_paths` and the `@realdata` parity suite, which need
    the real dir / manage the env directly).
    """

    # `request.keywords` aggregates the item's markers (incl. class/module
    # pytestmark). `FixtureRequest.node` is untyped, so read markers off it.
    if "real_data_dir" in request.keywords:
        return
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "pearlarr_data"))


@pytest.fixture(autouse=True)
def drop_exported_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop the `PEARLARR_*__*` settings the shell exports, so no test's config is merged with the developer's own.

    The end-to-end tests leave qBittorrent out of their config so their runs are dry runs. An exported qBittorrent
    host would be merged over it and make those runs real. A test that wants an override sets it itself.
    """

    for name in list(os.environ):
        if name.startswith(ENV_CONFIG_PREFIX) and ENV_CONFIG_DELIMITER in name.removeprefix(ENV_CONFIG_PREFIX):
            monkeypatch.delenv(name)


@pytest.fixture
def app_logger() -> Iterator[logging.Logger]:
    """The real app logger, isolated: handlers/filters/level/propagate restored.

    Starts at DEBUG so nothing is level-gated by default. Tests pinning gated
    output set the level they need on the yielded logger.
    """

    log = logging.getLogger(LOG_NAME)
    saved_handlers = list(log.handlers)
    saved_filters = list(log.filters)
    saved_level = log.level
    saved_propagate = log.propagate
    log.handlers.clear()
    log.filters.clear()
    log.setLevel(logging.DEBUG)
    log.propagate = False
    yield log
    for handler in log.handlers:
        if handler not in saved_handlers:
            handler.close()
    log.handlers[:] = saved_handlers
    log.filters[:] = saved_filters
    log.setLevel(saved_level)
    log.propagate = saved_propagate


@pytest.fixture
def logger() -> Iterator[logging.Logger]:
    """An isolated quiet logger (NullHandler, no propagation, WARNING).

    Config (logger name, no-propagation, level) comes from the single shared
    `builders.make_logger` factory, so the fixture and the construction-time
    builders that also call it can't drift. On top of that the fixture brackets a
    handler reset on BOTH setup and teardown, so a level bump or an attached
    handler in one test can't leak into the next under randomized ordering (tests
    run sequentially, so the bracketing is total).
    """

    log = make_logger()
    log.handlers.clear()
    log.addHandler(logging.NullHandler())
    yield log
    log.handlers.clear()
    log.setLevel(logging.WARNING)
