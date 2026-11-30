# pyright: strict
"""Tests for the `cache` commands, checked by what a user sees.

They cover backup, restore, remove, check and stats on a healthy database, a corrupt one and a missing one, and the
refusal while a run holds the lock. Most tests call the command's function, which returns the bool the CLI turns into
its exit code, and read its stdout and stderr and the files it writes or leaves alone. A test runs the real CLI through
`CliRunner` when the exit code or the whole output is the point. A restore into a read-only data directory is in
`test_cli_run_output.py`.
"""

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pearlarr.cache import CacheStore
from pearlarr.cli import cache_backup, cache_check, cache_remove, cache_restore, cache_stats, pearlarr_cli
from pearlarr.config import Arr
from pearlarr.runlock import single_instance_lock

from .builders import write_cache_db


class TestCacheRoundTrip:
    """`cache_backup`/`cache_restore`/`cache_remove` round-trip and clean up the cache db.

    Backup-then-restore preserves data and clears a leftover WAL/SHM sidecar. Remove deletes the db and its sidecars.
    """

    def test_backup_then_restore_preserves_data(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        write_cache_db(tmp_path, series_id=7, name="X")

        assert cache_backup() is True
        assert (tmp_path / "cache.backup.db").exists()
        # Success is confirmed out loud (on stdout), not silently.
        assert f"Backed up cache to {tmp_path / 'cache.backup.db'}" in capsys.readouterr().out

        # A leftover WAL next to cache.db must not shadow the restored snapshot.
        # restore clears the sidecars before swapping the copy into place.
        (tmp_path / "cache.db-wal").write_text("stale")

        assert cache_restore() is True
        assert f"Restored cache from {tmp_path / 'cache.backup.db'}" in capsys.readouterr().out
        # Copy-restore: the backup SURVIVES (a post-restore corruption can be
        # restored again) and no temp file is left behind.
        assert (tmp_path / "cache.backup.db").exists()
        assert not (tmp_path / "cache.db.tmp").exists()
        assert not (tmp_path / "cache.db-wal").exists()  # leftover sidecar cleared

        # Restore is repeatable off the surviving backup.
        assert cache_restore() is True
        capsys.readouterr()  # drain the second success echo (keeps it off the terminal under -s)

        # The restored db still holds the original cached title.
        store = CacheStore.open_readonly(str(tmp_path / "cache.db"))
        try:
            cached = store.get_cached_title(Arr.SONARR, 7)
            assert cached is not None
            assert cached.name == "X"
        finally:
            store.close()

    def test_remove_deletes_db_and_sidecars(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        write_cache_db(tmp_path)
        (tmp_path / "cache.db-wal").write_text("stale")
        (tmp_path / "cache.db-shm").write_text("stale")

        assert cache_remove() is True
        assert f"Removed {tmp_path / 'cache.db'}" in capsys.readouterr().out
        assert not (tmp_path / "cache.db").exists()
        assert not (tmp_path / "cache.db-wal").exists()
        assert not (tmp_path / "cache.db-shm").exists()


class TestHealthyDiagnostics:
    """`cache_check` succeeds on a healthy db and reports its integrity as ok."""

    def test_check_reports_a_healthy_db_as_ok(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        write_cache_db(tmp_path)

        assert cache_check() is True
        assert "integrity: ok" in capsys.readouterr().out


def test_cache_stats_pins_the_padded_human_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 17-column padded labels and a two-decimal MiB size.
    monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
    write_cache_db(tmp_path)

    result = CliRunner().invoke(pearlarr_cli, ["cache", "stats"])

    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    assert lines[:7] == [
        "entries:         1",
        "anilist_meta:    0",
        "sonarr_parse:    0",
        "pending_imports: 0",
        "guard_facts:     0",
        "tvdb_orders:     0",
        "scene_mappings:  0",
    ]
    size = re.fullmatch(r"size:            (\d+\.\d\d) MiB", lines[7])
    assert size is not None
    assert float(size[1]) > 0  # the db's real size, never a placeholder zero
    assert len(lines) == 8


class TestCorruptDatabaseIsReportedNotCrashed:
    """A corrupt cache.db is reported cleanly, never tracebacks."""

    def test_check_on_corrupt_db_returns_false_without_raising(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        (tmp_path / "cache.db").write_text("not a database")

        # Reporting bad integrity is this command's whole job, so it must not crash
        # on the very corruption it diagnoses. The failure line goes to stderr.
        assert cache_check() is False
        assert "integrity" in capsys.readouterr().err

    def test_stats_on_corrupt_db_returns_false_without_raising(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        (tmp_path / "cache.db").write_text("not a database")

        assert cache_stats() is False
        assert "Cache stats failed" in capsys.readouterr().err

    def test_failed_backup_leaves_no_partial_snapshot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        (tmp_path / "cache.db").write_text("not a database")

        # A torn snapshot must not survive a failed backup: a later restore would
        # move it over the live database.
        assert cache_backup() is False
        assert "Cache backup failed" in capsys.readouterr().err
        assert not (tmp_path / "cache.backup.db").exists()
        assert not (tmp_path / "cache.backup.db.tmp").exists()

    def test_failed_backup_preserves_the_previous_good_backup(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        write_cache_db(tmp_path, series_id=7, name="X")
        assert cache_backup() is True

        # The live db going corrupt is the very scenario backups exist for. The
        # failed re-backup must leave the good snapshot restorable.
        (tmp_path / "cache.db").write_text("not a database")
        assert cache_backup() is False
        # The failure line itself is pinned by test_failed_backup_leaves_no_partial_snapshot.
        # here we only drain it so the real echo stays off the terminal under `-s`.
        capsys.readouterr()

        store = CacheStore.open_readonly(str(tmp_path / "cache.backup.db"))
        try:
            cached = store.get_cached_title(Arr.SONARR, 7)
            assert cached is not None
            assert cached.name == "X"
        finally:
            store.close()


class TestActiveRunGuard:
    """Cache commands refuse while a run holds the lock."""

    def test_remove_refuses_while_a_run_holds_the_lock(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        write_cache_db(tmp_path)

        # Holding the single-instance lock on the data dir simulates an active run.
        # remove must refuse and leave the live db untouched.
        with single_instance_lock(str(tmp_path)):
            assert cache_remove() is False
        assert (tmp_path / "cache.db").exists()
        # The refusal is a user-facing stderr line, not a silent no-op (capturing
        # it also keeps it off the terminal under `-s`).
        assert "another pearlarr run is active" in capsys.readouterr().err.lower()

    def test_restore_refuses_while_a_run_holds_the_lock(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        write_cache_db(tmp_path)
        assert cache_backup() is True

        with single_instance_lock(str(tmp_path)):
            assert cache_restore() is False
        # Refused before touching anything: the backup is still there to restore.
        assert (tmp_path / "cache.backup.db").exists()
        assert (tmp_path / "cache.db").exists()
        # The refusal is a user-facing stderr line, not a silent no-op (capturing
        # it also keeps it off the terminal under `-s`).
        assert "another pearlarr run is active" in capsys.readouterr().err.lower()

    def test_backup_refuses_while_a_run_holds_the_lock(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))
        write_cache_db(tmp_path)

        # A mid-run snapshot would capture half-committed run state. Backup
        # refuses like restore/remove and writes nothing.
        with single_instance_lock(str(tmp_path)):
            assert cache_backup() is False
        assert not (tmp_path / "cache.backup.db").exists()
        assert "another pearlarr run is active" in capsys.readouterr().err.lower()


class TestMissingFilesAreReportedNotRaised:
    """A missing cache/backup file is one hinting stderr line and exit 1, leaving stdout clean for scripts."""

    @pytest.mark.parametrize(
        ("command", "what", "file", "hint"),
        [
            pytest.param("backup", "cache database", "cache.db", "it is created by the first run", id="backup"),
            pytest.param("stats", "cache database", "cache.db", "it is created by the first run", id="stats"),
            pytest.param("check", "cache database", "cache.db", "it is created by the first run", id="check"),
            pytest.param("remove", "cache database", "cache.db", "nothing to remove", id="remove"),
            pytest.param("restore", "backup", "cache.backup.db", "run pearlarr cache backup first", id="restore"),
        ],
    )
    def test_each_cache_command_reports_a_missing_file_with_a_hint(
        self,
        command: str,
        what: str,
        file: str,
        hint: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("PEARLARR_DATA_DIR", str(tmp_path))

        result = CliRunner().invoke(pearlarr_cli, ["cache", command])

        # The line names what's missing and how to get one, so a fresh install
        # isn't met with a bare "No file at ...".
        assert result.exit_code == 1
        assert result.stderr == f"No {what} at {tmp_path / file} - {hint}\n"
        assert result.stdout == ""
