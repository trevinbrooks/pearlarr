"""Persistent run cache: `CacheStore` owns `cache.db`, its schema, freshness checks, and writes.

Writes stage in a deferred transaction until the next `save` outside a dry run commits them (a run saves
after each title). Do NOT set `isolation_level=None` on its connection: real autocommit commits staged
writes and breaks that gate.
One `CacheStore` per arr, never shared across arrs or threads.
"""

import contextlib
import json
import logging
import os
import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, NamedTuple, TypedDict, override

from . import __version__
from .config import Arr
from .json_narrow import is_json_obj
from .log import LOG_NAME
from .output import hub_note
from .pending_import import OwnedAtGrab
from .scene_numbers import CachedSceneMappings
from .sqlite_util import connect, open_or_quarantine, rollback_and_close
from .stamps import parse_stamp, parse_stamp_or_none, stamp_of
from .tvdb_orders import CachedOrders, SeriesNumbering

# `CREATE TABLE IF NOT EXISTS` never alters an existing table: shape changes need a SCHEMA_VERSION bump + migration.
# anilist_meta / sonarr_parse expose `fetched_at` as a VIRTUAL generated column, indexed for the TTL sweep's DELETE.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS entries (
    arr        TEXT    NOT NULL,
    anilist_id INTEGER NOT NULL,
    name       TEXT,
    url        TEXT,
    coverage   TEXT,
    updated_at TEXT,
    fallback_satisfied INTEGER NOT NULL DEFAULT 0,
    -- The TVDB order the entry's Sonarr series was numbered by when it was checked, NULL when none was recorded.
    season_type TEXT,
    -- Sonarr's count of that series' episodes then, NULL when none was recorded.
    series_row_count INTEGER,
    PRIMARY KEY (arr, anilist_id)
);

CREATE TABLE IF NOT EXISTS anilist_meta (
    anilist_id INTEGER PRIMARY KEY,
    record     BLOB NOT NULL,
    fetched_at TEXT GENERATED ALWAYS AS (record ->> 'fetched_at') VIRTUAL
);
CREATE INDEX IF NOT EXISTS ix_anilist_meta_fetched ON anilist_meta (fetched_at);

CREATE TABLE IF NOT EXISTS sonarr_parse (
    filename   TEXT PRIMARY KEY,
    record     BLOB NOT NULL,
    fetched_at TEXT GENERATED ALWAYS AS (record ->> 'fetched_at') VIRTUAL
);
CREATE INDEX IF NOT EXISTS ix_sonarr_parse_fetched ON sonarr_parse (fetched_at);

CREATE TABLE IF NOT EXISTS pending_imports (
    arr      TEXT NOT NULL,
    -- One record per torrent (lowercase hash): every entry that grabbed it rides the record as a claim, beside the
    -- grab's map of its files, which the import imports.
    infohash TEXT NOT NULL,
    record   BLOB NOT NULL,
    PRIMARY KEY (arr, infohash)
);

CREATE TABLE IF NOT EXISTS guard_facts (
    arr        TEXT    NOT NULL,
    anilist_id INTEGER NOT NULL,
    -- One guard-evidence row per entry, refreshed whole at each seed. No FK: an orphan row is inert.
    record     BLOB    NOT NULL,
    PRIMARY KEY (arr, anilist_id)
);

CREATE TABLE IF NOT EXISTS history_checkpoints (
    arr        TEXT PRIMARY KEY,
    since_date TEXT    NOT NULL,
    last_id    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS tvdb_orders (
    -- One record per series, every TVDB order SkyHook lists for it, replaced whole on each fetch. Never evicted.
    tvdb_id INTEGER PRIMARY KEY,
    record  BLOB    NOT NULL
);

CREATE TABLE IF NOT EXISTS scene_mappings (
    -- One record per series, TheXEM's scene mappings of it, replaced whole on each read. Never evicted.
    tvdb_id INTEGER PRIMARY KEY,
    record  BLOB    NOT NULL
);
"""

# Current cache.db schema version, stored in `PRAGMA user_version`.
SCHEMA_VERSION = 9

_LOG = logging.getLogger(f"{LOG_NAME}.cache")


class CacheSchemaError(RuntimeError):
    """The cache db was written by a newer pearlarr. Refuse to open it.

    Deliberately NOT a `sqlite3.DatabaseError`, so the quarantine path never eats it.
    """


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    """Check if a column exists in a table via PRAGMA table_info."""

    return column in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _migrate_0_to_1(conn: sqlite3.Connection) -> None:
    """v0 = any pre-versioning db. Add the columns that shipped after the first cut."""

    if not _has_column(conn, "entries", "fallback_satisfied"):
        conn.execute("ALTER TABLE entries ADD COLUMN fallback_satisfied INTEGER NOT NULL DEFAULT 0")


def _migrate_1_to_2(conn: sqlite3.Connection) -> None:
    """Rebuild `pending_imports` with `al_id` in the PK (SQLite cannot alter a PK)."""

    if _has_column(conn, "pending_imports", "al_id"):
        return
    conn.execute(
        "CREATE TABLE pending_imports_v2 ("
        "arr TEXT NOT NULL, infohash TEXT NOT NULL, "
        "al_id INTEGER NOT NULL DEFAULT 0, record BLOB NOT NULL, "
        "PRIMARY KEY (arr, infohash, al_id))",
    )
    conn.execute(
        "INSERT INTO pending_imports_v2 (arr, infohash, al_id, record) "
        "SELECT arr, infohash, COALESCE(record ->> 'al_id', 0), record FROM pending_imports",
    )
    conn.execute("DROP TABLE pending_imports")
    conn.execute("ALTER TABLE pending_imports_v2 RENAME TO pending_imports")


def _migrate_2_to_3(conn: sqlite3.Connection) -> None:
    """Backfill one `guard_facts` row per Sonarr title, then strip `guards` from every blob."""

    if conn.execute("SELECT EXISTS (SELECT 1 FROM guard_facts)").fetchone()[0]:
        return
    # The table is the one `_SCHEMA` just created, unless a release before v8 began this upgrade and never finished it.
    title_column = "al_id" if _has_column(conn, "guard_facts", "al_id") else "anilist_id"
    # `record` stays a BARE column, so SQLite's min/max guarantee picks it from the MAX(added_at) row.
    # `json_type` drops a JSON-null guards value, which `->` would pass as 'null'.
    conn.execute(
        f"INSERT INTO guard_facts (arr, {title_column}, record) "
        "SELECT arr, al_id, jsonb(record -> 'guards') FROM ("
        "SELECT arr, al_id, record, MAX(record ->> 'added_at') "
        "FROM pending_imports "
        "WHERE arr = 'sonarr' AND al_id != 0 "
        "AND json_type(record, '$.guards') = 'object' "
        "GROUP BY arr, al_id)",
    )
    conn.execute("UPDATE pending_imports SET record = jsonb_remove(record, '$.guards')")


def _migrate_3_to_4(conn: sqlite3.Connection) -> None:
    """Null the id-form names an unreachable AniList once stored, so the next cached read resolves them."""

    # The pattern is the frozen v3-era form of `arr_run_state.unresolved_label`, spelled
    # out on purpose so the migration never tracks the live label.
    conn.execute("UPDATE entries SET name = NULL WHERE name LIKE 'AniList #%'")


@dataclass(frozen=True, slots=True, kw_only=True)
class _PendingImportV4:
    """One v4 `pending_imports` row narrowed once: the per-title row shape before the torrent-level merge."""

    anilist_id: int
    series_id: int
    title: str | None
    coverage: str | None
    url: str | None
    ordered_episode_ids: list[int]
    names: dict[str, Any]
    preowned_episode_ids: list[int]
    slice_coverage: str | None
    added_at: str
    release_group: str
    is_dual_audio: bool
    seadex_files: list[str]
    release_sizes: list[int]
    file_episode_map: dict[str, list[int]]
    episode_ids: list[int]
    excluded_files: list[str]
    awaiting_cleanup: bool

    @classmethod
    def from_row(cls, raw: dict[str, Any]) -> "_PendingImportV4":
        """Narrow a stored v4 dict with the defaults its reader applied."""

        return cls(
            anilist_id=raw.get("al_id", 0),
            series_id=raw.get("series_id", 0),
            title=raw.get("title"),
            coverage=raw.get("coverage"),
            url=raw.get("url"),
            ordered_episode_ids=list(raw.get("ordered_episode_ids", [])),
            names=dict(raw.get("names", {})),
            preowned_episode_ids=list(raw.get("preowned_episode_ids", [])),
            slice_coverage=raw.get("slice_coverage"),
            added_at=raw.get("added_at", ""),
            release_group=raw.get("release_group", ""),
            is_dual_audio=bool(raw.get("is_dual_audio", False)),
            seadex_files=list(raw.get("seadex_files", [])),
            release_sizes=list(raw.get("release_sizes", [])),
            file_episode_map={name: list(ids) for name, ids in raw.get("file_episode_map", {}).items()},
            episode_ids=list(raw.get("episode_ids", [])),
            excluded_files=list(raw.get("excluded_files", [])),
            awaiting_cleanup=bool(raw.get("awaiting_cleanup")),
        )

    def claim(self) -> dict[str, Any]:
        """The v5 claim this row becomes, its fields carried as stored (a claim with no window stays without one).

        Only a row from before the window (a legacy `episode_ids` list) derives one: its file map's and the list's ids.
        """

        ordered = self.ordered_episode_ids
        if not ordered and self.episode_ids:
            ordered = sorted(
                {i for ids in self.file_episode_map.values() for i in ids if i} | {i for i in self.episode_ids if i}
            )
        return {
            "al_id": self.anilist_id,
            "series_id": self.series_id,
            "title": self.title,
            "coverage": self.coverage,
            "url": self.url,
            "ordered_episode_ids": ordered,
            "names": self.names,
            "preowned_episode_ids": self.preowned_episode_ids,
            "slice_coverage": self.slice_coverage,
        }


def _merge_v4_rows(infohash: str, rows: Sequence[_PendingImportV4]) -> dict[str, Any]:
    """One torrent's v4 rows (`al_id` order) as the v5 row: the first row's facts, the file maps unioned."""

    first = rows[0]
    if any(row.release_group != first.release_group or row.is_dual_audio != first.is_dual_audio for row in rows):
        _LOG.debug(f"pending import rows of {infohash} disagree on their release; keeping title {first.anilist_id}'s")
    stamps = [moment for row in rows if (moment := parse_stamp_or_none(row.added_at)) is not None]
    file_episode_map: dict[str, list[int]] = {}
    for row in rows:
        for name, ids in row.file_episode_map.items():
            file_episode_map.setdefault(name, ids)
    excluded = dict.fromkeys(name for row in rows for name in row.excluded_files if name not in file_episode_map)
    return {
        "infohash": infohash,
        "release_group": first.release_group,
        "is_dual_audio": first.is_dual_audio,
        "seadex_files": first.seadex_files,
        "added_at": stamp_of(min(stamps)) if stamps else "",
        "file_episode_map": file_episode_map,
        "claims": [row.claim() for row in rows],
        "excluded_files": list(excluded),
        "release_sizes": first.release_sizes,
        "awaiting_cleanup": all(row.awaiting_cleanup for row in rows),
    }


def _migrate_4_to_5(conn: sqlite3.Connection) -> None:
    """Merge the per-title `pending_imports` rows into one row per torrent, each old row a claim."""

    if not _has_column(conn, "pending_imports", "al_id"):
        return
    grouped: dict[tuple[str, str], list[_PendingImportV4]] = {}
    for arr, infohash, rec_json in conn.execute(
        "SELECT arr, LOWER(infohash), json(record) FROM pending_imports ORDER BY arr, LOWER(infohash), al_id",
    ):
        grouped.setdefault((arr, infohash), []).append(_PendingImportV4.from_row(json.loads(rec_json)))
    conn.execute(
        "CREATE TABLE pending_imports_v5 ("
        "arr TEXT NOT NULL, infohash TEXT NOT NULL, record BLOB NOT NULL, "
        "PRIMARY KEY (arr, infohash))",
    )
    conn.executemany(
        "INSERT INTO pending_imports_v5 (arr, infohash, record) VALUES (?, ?, jsonb(?))",
        [(arr, infohash, json.dumps(_merge_v4_rows(infohash, rows))) for (arr, infohash), rows in grouped.items()],
    )
    conn.execute("DROP TABLE pending_imports")
    conn.execute("ALTER TABLE pending_imports_v5 RENAME TO pending_imports")


def _migrate_5_to_6(conn: sqlite3.Connection) -> None:
    """Add `entries.season_type` (`_SCHEMA` already created the `tvdb_orders` table)."""

    if not _has_column(conn, "entries", "season_type"):
        conn.execute("ALTER TABLE entries ADD COLUMN season_type TEXT")


def _migrate_6_to_7(conn: sqlite3.Connection) -> None:
    """Drop `torrent_hashes` and its index. Nothing reads the hashes of the torrents a title grabbed."""

    conn.execute("DROP TABLE IF EXISTS torrent_hashes")


def _migrate_7_to_8(conn: sqlite3.Connection) -> None:
    """Rename the `al_id` columns, and each stored claim's `al_id` key, to `anilist_id`."""

    for table in ("entries", "anilist_meta", "guard_facts"):
        # `_SCHEMA` already created a table an older db lacked, under the new name.
        if _has_column(conn, table, "al_id"):
            conn.execute(f"ALTER TABLE {table} RENAME COLUMN al_id TO anilist_id")
    for arr, infohash, rec_json in conn.execute("SELECT arr, infohash, json(record) FROM pending_imports").fetchall():
        record = json.loads(rec_json)
        # Each claim keeps its keys in order, so a migrated record reads as one written today.
        record["claims"] = [
            {"anilist_id" if key == "al_id" else key: value for key, value in claim.items()}
            for claim in record.get("claims", [])
        ]
        conn.execute(
            "UPDATE pending_imports SET record = jsonb(?) WHERE arr = ? AND infohash = ?",
            (json.dumps(record), arr, infohash),
        )


def _migrate_8_to_9(conn: sqlite3.Connection) -> None:
    """Add `entries.series_row_count`."""

    if not _has_column(conn, "entries", "series_row_count"):
        conn.execute("ALTER TABLE entries ADD COLUMN series_row_count INTEGER")


_MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    0: _migrate_0_to_1,
    1: _migrate_1_to_2,
    2: _migrate_2_to_3,
    3: _migrate_3_to_4,
    4: _migrate_4_to_5,
    5: _migrate_5_to_6,
    6: _migrate_6_to_7,
    7: _migrate_7_to_8,
    8: _migrate_8_to_9,
}


def _ensure_schema(conn: sqlite3.Connection, path: str) -> None:
    """Ensure the schema and bring an older db up to `SCHEMA_VERSION`."""

    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version > SCHEMA_VERSION:
        raise CacheSchemaError(
            f"Cache database at {path} uses schema v{version}, newer than this pearlarr understands "
            f"(v{SCHEMA_VERSION}) - it was written by a newer release - upgrade pearlarr, or move the "
            "file away to start a fresh cache",
        )
    fresh = conn.execute("SELECT count(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0] == 0
    # `executescript` implicitly COMMITs first, a no-op this early in load.
    conn.executescript(_SCHEMA)
    if fresh:
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        return
    for step in range(version, SCHEMA_VERSION):
        # SQLite DDL is transactional, so a failed step rolls back whole, version included.
        conn.execute("BEGIN")
        try:
            _MIGRATIONS[step](conn)
            conn.execute(f"PRAGMA user_version={step + 1}")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        hub_note(f"Migrated the cache database schema v{step} -> v{step + 1}")


def row_payload(row: dict[str, Any] | None, key: str) -> dict[str, Any] | None:
    """The non-empty payload object a stored row holds under `key`, else None."""

    if not isinstance(row, dict):
        return None
    payload = row.get(key)
    return payload if is_json_obj(payload) and payload else None


def stamp_is_fresh(row: dict[str, Any], cutoff: datetime) -> bool:
    """True if the row's `fetched_at` parses and is at or after `cutoff`."""

    try:
        return parse_stamp(row.get("fetched_at", "")) >= cutoff
    except (TypeError, ValueError):
        return False


class CachedTitleUpdate(TypedDict, total=False):
    """The fixed shape of a per-title cache update / a `update` payload."""

    name: str
    url: str
    coverage: str
    updated_at: "str | datetime"
    fallback_satisfied: bool
    """Whether a public fallback satisfied the title."""
    season_type: str
    """The TVDB order the title's Sonarr series was numbered by when it was checked."""
    series_row_count: int | None
    """Sonarr's count of that series' episodes then. None when Sonarr sent none."""


@dataclass(frozen=True, slots=True)
class CachedTitle:
    """One `entries` row, read in a single query."""

    updated_at: str | None
    """SeaDex's update time the title was cached under. None while the title waits on a check."""
    name: str | None
    url: str | None
    coverage: str | None
    fallback_satisfied: bool
    season_type: str | None
    series_row_count: int | None

    def cached_under(self, seadex_updated_at: datetime) -> bool:
        """Whether the title is cached under this SeaDex update time."""

        return self.updated_at == stamp_of(seadex_updated_at)

    @property
    def numbering(self) -> SeriesNumbering:
        """How Sonarr numbered the title's series when the title was checked, as aired when none was recorded."""

        return SeriesNumbering.of(self.season_type, self.series_row_count)


@dataclass(frozen=True, slots=True)
class HistoryCheckpoint:
    """One arr's history cursor: when its history was last read + the last-seen record's monotone id."""

    since_date: str
    """The time of the read that left it, by pearlarr's clock (ISO8601 UTC). The next read asks from a little before
    it. An older cache may hold the arr's own stamp of its newest record here."""
    last_id: int
    """The per-arr autoincrement id, for strict `record.id > last_id` dedup across the re-query overlap."""


_CACHED_TITLE_COLUMNS = (
    "name",
    "url",
    "coverage",
    "updated_at",
    "fallback_satisfied",
    "season_type",
    "series_row_count",
)


class _JsonTable(NamedTuple):
    """One JSONB block: its table and key column(s), interpolated into the `_json_*` helpers' SQL."""

    table: str
    key_cols: tuple[str, ...]


_ANILIST_META = _JsonTable("anilist_meta", ("anilist_id",))
_SONARR_PARSE = _JsonTable("sonarr_parse", ("filename",))
_PENDING_IMPORTS = _JsonTable("pending_imports", ("arr", "infohash"))
_GUARD_FACTS = _JsonTable("guard_facts", ("arr", "anilist_id"))
_TVDB_ORDERS = _JsonTable("tvdb_orders", ("tvdb_id",))
_SCENE_MAPPINGS = _JsonTable("scene_mappings", ("tvdb_id",))


class CacheStats(NamedTuple):
    """Row counts per cache table plus the on-disk size in bytes."""

    entries: int
    anilist_meta: int
    sonarr_parse: int
    pending_imports: int
    guard_facts: int
    tvdb_orders: int
    scene_mappings: int
    size_bytes: int


def _arr_key(arr: Arr) -> str:
    """The text stored for an `Arr` (`"sonarr"` / `"radarr"`)."""

    return str(arr)


def selection_hash_key(arr: Arr) -> str:
    """The `kv` key holding the selection hash an arr's cached titles were stored under."""

    return f"selection_digest_{_arr_key(arr)}"


class AbstractCacheStore(ABC):
    """The instance facade run collaborators depend on. The `load` / `open_readonly` constructors stay off it."""

    @abstractmethod
    def save(self, *, dry_run: bool) -> None: ...
    @abstractmethod
    def close(self) -> None: ...
    @abstractmethod
    def selection_changed(self, arr: Arr, selection_hash: str) -> bool: ...
    @abstractmethod
    def store_selection_hash(self, arr: Arr, selection_hash: str) -> None: ...
    @abstractmethod
    def get_cached_title(self, arr: Arr, anilist_id: int) -> CachedTitle | None: ...
    @abstractmethod
    def update_cached_title(self, arr: Arr, anilist_id: int, update: CachedTitleUpdate) -> None: ...
    @abstractmethod
    def uncache_title(self, arr: Arr, anilist_id: int) -> None: ...
    @abstractmethod
    def iter_anilist_meta(self) -> Iterator[tuple[int, dict[str, Any]]]: ...
    @abstractmethod
    def get_anilist_meta(self, anilist_id: int) -> dict[str, Any] | None: ...
    @abstractmethod
    def put_anilist_meta(self, anilist_id: int, row: dict[str, Any]) -> None: ...
    @abstractmethod
    def evict_anilist_meta(self, cutoff: datetime) -> int: ...
    @abstractmethod
    def get_sonarr_parse(self, filename: str) -> dict[str, Any] | None: ...
    @abstractmethod
    def put_sonarr_parse(self, filename: str, row: dict[str, Any]) -> None: ...
    @abstractmethod
    def evict_sonarr_parse(self, cutoff: datetime) -> int: ...
    @abstractmethod
    def get_pending_import_rows(self, arr: Arr) -> dict[str, dict[str, Any]]: ...
    @abstractmethod
    def get_pending_import_row(self, arr: Arr, infohash: str) -> dict[str, Any] | None: ...
    @abstractmethod
    def get_pending_import_rows_for_series(self, arr: Arr, series_id: int) -> dict[str, dict[str, Any]]: ...
    @abstractmethod
    def put_pending_import_row(self, arr: Arr, infohash: str, row: dict[str, Any]) -> None: ...
    @abstractmethod
    def drop_pending_import_row(self, arr: Arr, infohash: str) -> None: ...
    @abstractmethod
    def other_arr_holds(self, arr: Arr, infohash: str) -> bool: ...
    @abstractmethod
    def put_guards(self, arr: Arr, anilist_id: int, guards: OwnedAtGrab) -> None: ...
    @abstractmethod
    def get_guards(self, arr: Arr) -> dict[int, OwnedAtGrab]: ...
    @abstractmethod
    def get_tvdb_orders(self, tvdb_id: int) -> CachedOrders | None: ...
    @abstractmethod
    def put_tvdb_orders(self, tvdb_id: int, row: CachedOrders) -> None: ...
    @abstractmethod
    def get_scene_mappings(self, tvdb_id: int) -> CachedSceneMappings | None: ...
    @abstractmethod
    def put_scene_mappings(self, tvdb_id: int, row: CachedSceneMappings) -> None: ...
    @abstractmethod
    def get_history_checkpoint(self, arr: Arr) -> HistoryCheckpoint | None: ...
    @abstractmethod
    def put_history_checkpoint(self, arr: Arr, checkpoint: HistoryCheckpoint) -> None: ...
    @abstractmethod
    def stats(self) -> CacheStats: ...
    @abstractmethod
    def integrity_check(self) -> str: ...


class CacheStore(AbstractCacheStore):
    """Owns the cache database: schema, freshness checks, and persistence."""

    def __init__(self, conn: sqlite3.Connection, path: str, *, on_memory: bool) -> None:
        self._conn = conn
        self._path = path
        # True while backed by an in-memory db. The first save outside a dry run promotes it to `path`.
        self._on_memory = on_memory

    # -- lifecycle -----------------------------------------------------------

    @classmethod
    def load(
        cls,
        path: str,
        *,
        config_hash: str,
    ) -> "CacheStore":
        """Open the cache db (or an in-memory one) and reconcile the stored version and config hash.

        A missing file opens `:memory:`, promoted at the first real save. `config_hash` is informational only.
        """

        exists = os.path.exists(path)
        # Fail-closed on transient errors, fail-open (quarantine + `:memory:`) on real corruption.
        conn, fell_back = open_or_quarantine(
            path if exists else ":memory:",
            ensure=lambda c: _ensure_schema(c, path),
            what="Cache database",
            recovery="started a fresh cache (titles will be re-checked; "
            "pending-import tracking reset, so recent grabs may be re-offered)",
        )
        if fell_back:
            exists = False
        store = cls(conn, path, on_memory=not exists)
        store._reconcile(config_hash)
        return store

    @classmethod
    def open_readonly(cls, path: str) -> "CacheStore":
        """Open an existing cache db for a read-only diagnostic (`stats`/`check`).

        No WAL pragmas (a diagnostic must not mutate the file's journal mode), no schema ensure, no quarantine.
        """

        return cls(connect(path, ensure_wal=False), path, on_memory=False)

    def _reconcile(self, config_hash: str) -> None:
        """Store the current package version and config hash in `kv`."""

        self._set_kv("pearlarr_version", __version__)
        self._set_kv("config_checksum", config_hash)

    @override
    def save(self, *, dry_run: bool) -> None:
        """Persist staged writes, unless this is a dry run."""

        # Invariant: a dry run never commits, so every staged write is discarded on close and a dry run can never
        # cache a title.
        if dry_run:
            return
        if self._on_memory:
            self._promote()
        else:
            self._conn.commit()

    def _promote(self) -> None:
        """Promote the in-memory db to the on-disk file, durably."""

        self._conn.commit()
        tmp_path = self._path + ".promote.tmp"
        # Clear any temp left by a previously-aborted promote.
        for suffix in ("", "-wal", "-shm"):
            with contextlib.suppress(OSError):
                os.remove(tmp_path + suffix)
        disk: sqlite3.Connection | None = None
        try:
            disk = sqlite3.connect(tmp_path)
            self._conn.backup(disk)
            disk.close()
            disk = None
            os.replace(tmp_path, self._path)  # atomic: cache.db is never a torn file
        finally:
            if disk is not None:
                disk.close()
            # Remove the temp (and any sidecars) if we failed before the rename.
            for suffix in ("", "-wal", "-shm"):
                with contextlib.suppress(OSError):
                    os.remove(tmp_path + suffix)
        self._conn.close()
        self._conn = connect(self._path)
        self._on_memory = False

    @override
    def close(self) -> None:
        """Roll back any uncommitted writes and close the connection."""

        rollback_and_close(self._conn)

    # -- version and hashes (kv) ---------------------------------------------

    def _set_kv(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO kv (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def _get_kv(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    @override
    def selection_changed(self, arr: Arr, selection_hash: str) -> bool:
        """Whether the arr's cached titles predate `selection_hash` (the selection settings changed)."""

        stored = self._get_kv(selection_hash_key(arr))
        return stored is not None and stored != selection_hash

    @override
    def store_selection_hash(self, arr: Arr, selection_hash: str) -> None:
        """Stage `selection_hash` as the settings this arr's cached titles reflect.

        Only a full-library re-check may store it.
        """

        self._set_kv(selection_hash_key(arr), selection_hash)

    # -- cached titles (entries) ----------------------------------------------

    @override
    def get_cached_title(self, arr: Arr, anilist_id: int) -> CachedTitle | None:
        """A title's row in one query, or None."""

        row = self._conn.execute(
            "SELECT updated_at, name, url, coverage, fallback_satisfied, season_type, series_row_count FROM entries "
            "WHERE arr = ? AND anilist_id = ?",
            (_arr_key(arr), anilist_id),
        ).fetchone()
        return None if row is None else CachedTitle(row[0], row[1], row[2], row[3], bool(row[4]), row[5], row[6])

    @override
    def update_cached_title(
        self,
        arr: Arr,
        anilist_id: int,
        update: CachedTitleUpdate,
    ) -> None:
        """Merge fields into a title's row: only supplied ones, staged until a save point.

        An empty update writes nothing.
        """

        details: dict[str, Any] = dict(update)

        updated_at = details.get("updated_at")
        if isinstance(updated_at, datetime):
            details["updated_at"] = stamp_of(updated_at)

        supplied = [c for c in _CACHED_TITLE_COLUMNS if c in details]
        if not supplied:
            return
        # One upsert, not INSERT-then-UPDATE: an existing row updates ONLY the supplied columns (partial merge).
        # The names come from the closed _CACHED_TITLE_COLUMNS tuple, so the interpolation is safe.
        cols = ", ".join(supplied)
        placeholders = ", ".join("?" for _ in supplied)
        assignments = ", ".join(f"{c} = excluded.{c}" for c in supplied)
        self._conn.execute(
            f"INSERT INTO entries (arr, anilist_id, {cols}) VALUES (?, ?, {placeholders}) "
            f"ON CONFLICT (arr, anilist_id) DO UPDATE SET {assignments}",
            (_arr_key(arr), anilist_id, *(details[c] for c in supplied)),
        )

    @override
    def uncache_title(self, arr: Arr, anilist_id: int) -> None:
        """Clear a title's stamp: the arr's runs check the title again until a check caches it again.

        The rest of the row stays. Without a row this does nothing. Staged like any write.
        """

        self._conn.execute(
            "UPDATE entries SET updated_at = NULL WHERE arr = ? AND anilist_id = ?",
            (_arr_key(arr), anilist_id),
        )

    # -- JSONB blocks (shared plumbing) ---------------------------------------
    # Table/column names come only from the closed _JsonTable constants, so the f-string SQL isn't an injection
    # surface (same pattern as stats()).

    def _json_get(self, block: _JsonTable, key: tuple[int | str, ...]) -> dict[str, Any] | None:
        """The stored value under `key` in a JSONB block, or None."""

        where = " AND ".join(f"{c} = ?" for c in block.key_cols)
        row = self._conn.execute(
            f"SELECT json(record) FROM {block.table} WHERE {where}",
            key,
        ).fetchone()
        return json.loads(row[0]) if row else None

    def _json_put(self, block: _JsonTable, key: tuple[int | str, ...], row: dict[str, Any]) -> None:
        """Upsert a value into a JSONB block (staged, persisted at a save point)."""

        cols = ", ".join(block.key_cols)
        placeholders = ", ".join("?" for _ in block.key_cols)
        self._conn.execute(
            f"INSERT INTO {block.table} ({cols}, record) VALUES ({placeholders}, jsonb(?)) "
            f"ON CONFLICT ({cols}) DO UPDATE SET record = excluded.record",
            (*key, json.dumps(row)),
        )

    def _pending_import_rows(self, sql: str, params: tuple[int | str, ...]) -> dict[str, dict[str, Any]]:
        """Deserialize a `SELECT infohash, json(record)` pending-imports query, keyed by infohash."""

        return {infohash: json.loads(rec_json) for infohash, rec_json in self._conn.execute(sql, params)}

    def _evict_stale_json(self, block: _JsonTable, cutoff: datetime) -> int:
        """Delete rows older than `cutoff` (or stamp-less, which is otherwise un-evictable). Count deleted."""

        cursor = self._conn.execute(
            f"DELETE FROM {block.table} WHERE fetched_at < ? OR fetched_at IS NULL",
            (stamp_of(cutoff),),
        )
        return cursor.rowcount

    # -- AniList meta (JSONB + TTL) ------------------------------------------

    @override
    def iter_anilist_meta(self) -> Iterator[tuple[int, dict[str, Any]]]:
        """Yield `(anilist_id, answer)` for every cached answer, age unfiltered (see `stamp_is_fresh`)."""

        for anilist_id, rec_json in self._conn.execute(
            "SELECT anilist_id, json(record) FROM anilist_meta",
        ):
            yield anilist_id, json.loads(rec_json)

    @override
    def get_anilist_meta(self, anilist_id: int) -> dict[str, Any] | None:
        """The cached `{"fetched_at", "data"}` answer for an id, or None."""

        return self._json_get(_ANILIST_META, (anilist_id,))

    @override
    def put_anilist_meta(self, anilist_id: int, row: dict[str, Any]) -> None:
        """Upsert a cached AniList answer (staged, persisted at a save point)."""

        self._json_put(_ANILIST_META, (anilist_id,), row)

    # -- Sonarr parse cache (JSONB + TTL) ------------------------------------

    @override
    def get_sonarr_parse(self, filename: str) -> dict[str, Any] | None:
        """The stored `{"fetched_at", "episodes"}` row for a filename, or None."""

        return self._json_get(_SONARR_PARSE, (filename,))

    @override
    def put_sonarr_parse(self, filename: str, row: dict[str, Any]) -> None:
        """Upsert a Sonarr parse row (staged, persisted at a save point)."""

        self._json_put(_SONARR_PARSE, (filename,), row)

    # -- pending imports -----------------------------------------------------

    @override
    def get_pending_import_rows(self, arr: Arr) -> dict[str, dict[str, Any]]:
        """All pending imports for an arr, keyed by infohash (snapshot)."""

        return self._pending_import_rows(
            "SELECT infohash, json(record) FROM pending_imports WHERE arr = ?",
            (_arr_key(arr),),
        )

    @override
    def get_pending_import_row(self, arr: Arr, infohash: str) -> dict[str, Any] | None:
        """One torrent's stored pending import, or None."""

        return self._json_get(_PENDING_IMPORTS, (_arr_key(arr), infohash))

    @override
    def get_pending_import_rows_for_series(self, arr: Arr, series_id: int) -> dict[str, dict[str, Any]]:
        """The pending imports with a claim on one Sonarr `series_id`, keyed by infohash."""

        return self._pending_import_rows(
            "SELECT infohash, json(record) FROM pending_imports WHERE arr = ? AND EXISTS ("
            "SELECT 1 FROM json_each(record, '$.claims') WHERE value ->> 'series_id' = ?)",
            (_arr_key(arr), series_id),
        )

    @override
    def put_pending_import_row(self, arr: Arr, infohash: str, row: dict[str, Any]) -> None:
        """Upsert one torrent's pending import (staged, persisted at a save point)."""

        self._json_put(_PENDING_IMPORTS, (_arr_key(arr), infohash), row)

    @override
    def drop_pending_import_row(self, arr: Arr, infohash: str) -> None:
        """Delete one torrent's pending import."""

        self._conn.execute("DELETE FROM pending_imports WHERE arr = ? AND infohash = ?", (_arr_key(arr), infohash))

    @override
    def other_arr_holds(self, arr: Arr, infohash: str) -> bool:
        """Whether the OTHER arr has a pending import for the torrent.

        An exact key match: hashes are stored lowercase.
        """

        row = self._conn.execute(
            "SELECT 1 FROM pending_imports WHERE arr != ? AND infohash = ? LIMIT 1",
            (_arr_key(arr), infohash),
        ).fetchone()
        return row is not None

    @override
    def put_guards(self, arr: Arr, anilist_id: int, guards: OwnedAtGrab) -> None:
        """Upsert the title's guard-evidence row (staged, persisted at a save point)."""

        self._json_put(_GUARD_FACTS, (_arr_key(arr), anilist_id), asdict(guards))

    @override
    def get_guards(self, arr: Arr) -> dict[int, OwnedAtGrab]:
        """The arr's guard rows for titles with LIVE pending imports. Rows are immortal, nothing deletes one."""

        return {
            anilist_id: OwnedAtGrab.from_json(json.loads(rec_json))
            for anilist_id, rec_json in self._conn.execute(
                "SELECT anilist_id, json(record) FROM guard_facts WHERE arr = ? AND anilist_id IN ("
                "SELECT e.value ->> 'anilist_id' FROM pending_imports p, json_each(p.record, '$.claims') e WHERE p.arr = ?)",
                (_arr_key(arr), _arr_key(arr)),
            )
        }

    # -- TVDB orders -----------------------------------------------------------

    @override
    def get_tvdb_orders(self, tvdb_id: int) -> CachedOrders | None:
        """The series' stored orders at any age, or None (also for a row that no longer reads)."""

        raw = self._json_get(_TVDB_ORDERS, (tvdb_id,))
        return None if raw is None else CachedOrders.from_json(raw)

    @override
    def put_tvdb_orders(self, tvdb_id: int, row: CachedOrders) -> None:
        """Replace the series' stored orders (staged, persisted at a save point)."""

        self._json_put(_TVDB_ORDERS, (tvdb_id,), row.to_json())

    # -- scene mappings ----------------------------------------------------------

    @override
    def get_scene_mappings(self, tvdb_id: int) -> CachedSceneMappings | None:
        """The series' stored scene mappings at any age, or None (also for a row that no longer reads)."""

        raw = self._json_get(_SCENE_MAPPINGS, (tvdb_id,))
        return None if raw is None else CachedSceneMappings.from_json(raw)

    @override
    def put_scene_mappings(self, tvdb_id: int, row: CachedSceneMappings) -> None:
        """Replace the series' stored scene mappings (staged, persisted at a save point)."""

        self._json_put(_SCENE_MAPPINGS, (tvdb_id,), row.to_json())

    # -- history checkpoints --------------------------------------------------

    @override
    def get_history_checkpoint(self, arr: Arr) -> HistoryCheckpoint | None:
        """The arr's stored history cursor, or None before the first advance."""

        row = self._conn.execute(
            "SELECT since_date, last_id FROM history_checkpoints WHERE arr = ?",
            (_arr_key(arr),),
        ).fetchone()
        return None if row is None else HistoryCheckpoint(since_date=row[0], last_id=row[1])

    @override
    def put_history_checkpoint(self, arr: Arr, checkpoint: HistoryCheckpoint) -> None:
        """Upsert the arr's history cursor (staged, persisted at a save point)."""

        self._conn.execute(
            "INSERT INTO history_checkpoints (arr, since_date, last_id) VALUES (?, ?, ?) "
            "ON CONFLICT (arr) DO UPDATE SET since_date = excluded.since_date, last_id = excluded.last_id",
            (_arr_key(arr), checkpoint.since_date, checkpoint.last_id),
        )

    # -- maintenance: eviction, stats, integrity -----------------------------

    @override
    def evict_anilist_meta(self, cutoff: datetime) -> int:
        """Delete AniList-meta rows older than `cutoff` (or stamp-less). Count."""

        return self._evict_stale_json(_ANILIST_META, cutoff)

    @override
    def evict_sonarr_parse(self, cutoff: datetime) -> int:
        """Delete Sonarr parse rows older than `cutoff` (or stamp-less). Count."""

        return self._evict_stale_json(_SONARR_PARSE, cutoff)

    def _count(self, table: str) -> int:
        """Row count of one table (the name comes from `stats`'s closed literals).

        0 for a table the file predates: `stats` opens the file read-only, before any run has migrated it.
        """

        listed = self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,))
        if listed.fetchone() is None:
            return 0
        row = self._conn.execute(f"SELECT count(*) FROM {table}").fetchone()
        return int(row[0]) if row else 0

    @override
    def stats(self) -> CacheStats:
        """Row counts per table plus the on-disk size in bytes, incl. WAL (0 while in memory)."""

        size = 0
        if not self._on_memory:
            for suffix in ("", "-wal"):
                with contextlib.suppress(OSError):
                    size += os.path.getsize(self._path + suffix)
        return CacheStats(
            entries=self._count("entries"),
            anilist_meta=self._count("anilist_meta"),
            sonarr_parse=self._count("sonarr_parse"),
            pending_imports=self._count("pending_imports"),
            guard_facts=self._count("guard_facts"),
            tvdb_orders=self._count("tvdb_orders"),
            scene_mappings=self._count("scene_mappings"),
            size_bytes=size,
        )

    @override
    def integrity_check(self) -> str:
        """Run `PRAGMA quick_check` and return its result (`"ok"` when healthy)."""

        row = self._conn.execute("PRAGMA quick_check").fetchone()
        return str(row[0]) if row else "unknown"
