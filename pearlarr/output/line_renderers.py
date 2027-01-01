"""The shared traditional text grammar `ts LEVEL [where] message k=v` and its renderers."""

from __future__ import annotations

import contextlib
import glob
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar, Final, NamedTuple, TextIO, assert_never, final, override

from .events import (
    ArrRunFinished,
    ArrRunSummary,
    ArrRunSummaryReady,
    BootReady,
    BootStepFinished,
    BootStepProgressed,
    BootStepSlow,
    BootStepStarted,
    CacheBackedUp,
    CacheIntegrityReported,
    CacheRemoved,
    CacheRestored,
    CacheStatsReported,
    CapReached,
    ConfigMigrated,
    ConfigUpToDate,
    ConfigValidated,
    Diagnostic,
    EffectiveConfigShown,
    Event,
    GrabAction,
    GrabbedRow,
    GrabFailed,
    GrabStatus,
    ItemStarted,
    JsonValue,
    NeedsActionRow,
    NextRunScheduled,
    PathsShown,
    PearlarrStarted,
    Phase,
    PlacedBy,
    ReleaseLabel,
    ReleaseSkipped,
    RowFinished,
    ScanFinished,
    ScanStarted,
    ScheduledRunStarted,
    ScopeClosed,
    ScopeId,
    ScopeOpened,
    Severity,
    StarterConfigWritten,
    TitleDetail,
    TitleHeader,
    TitleRow,
    WaitFinished,
    WaitProgress,
    WaitStarted,
    severity_of,
)
from .hub import Renderer
from .scope_path import OpenScopes
from .wait_lines import ProgressLineThrottle, hand_import_names, hand_import_sentences
from ..log import LOG_NAME
from ..releases import SkipReason
from ..wait_types import OutcomeKind

TS_FORMAT: Final = "%Y-%m-%d %H:%M:%S"

_BACKUP_STAMP_FORMAT: Final = "%Y-%m-%d_%H%M%S"

# The rotation backstop, a module attribute so tests can monkeypatch it.
_BACKSTOP_MAX_BACKUPS = 500

# The JSON stream's envelope version (docs/output.md states the stability policy).
JSON_SCHEMA_VERSION: Final = 1

# Scalars for run events, plus lists and objects on the json-only cli facts (which never reach a text line).
type FieldValue = JsonValue


class Field(NamedTuple):
    """One `key=value` fact on a rendered line / json object."""

    key: str
    value: FieldValue


@dataclass(frozen=True, slots=True)
class _Line:
    """One rendered text line."""

    severity: Severity
    where: str | None
    message: str
    fields: tuple[Field, ...] = ()
    trace: str | None = None


# C0 (except tab), DEL and C1 escape to \xNN: external text must not break the grammar or drive the terminal.
_CTRL_TABLE: Final = str.maketrans(
    {0x0A: "\\n", 0x0D: "\\r"}
    | {code: f"\\x{code:02x}" for code in (*range(0x09), 0x0B, 0x0C, *range(0x0E, 0x20), 0x7F, *range(0x80, 0xA0))}
)


def _flat(text: str) -> str:
    """Escape control characters so a message can never break or forge the one-line grammar."""

    return text.translate(_CTRL_TABLE)


def _needs_quote(text: str) -> bool:
    return text == "" or '"' in text or "=" in text or any(ch.isspace() for ch in text)


def _field_text(value: FieldValue) -> str:
    # bool before int: bool is an int subclass.
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.2f}"
    # Containers and None appear only in the json-only cli facts. Compact-encode them so the formatter stays total.
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if _needs_quote(text):
        escaped = text.replace("\\", "\\\\").replace('"', '\\"').translate(_CTRL_TABLE)
        return f'"{escaped}"'
    return text.translate(_CTRL_TABLE)


def _logfmt(fields: tuple[Field, ...]) -> str:
    return " ".join(f"{field.key}={_field_text(field.value)}" for field in fields)


def _render_line(line: _Line, ts: str) -> str:
    parts = [ts, line.severity.name]
    if line.where:
        # Escaped like the message: scope labels carry external titles (Arr/AniList).
        parts.append(f"[{_flat(line.where)}]")
    parts.append(_flat(line.message))
    if line.fields:
        parts.append(_logfmt(line.fields))
    text = " ".join(parts)
    if line.trace:
        # The traceback is the sole multi-line carve-out (forensics, verbatim).
        text += "\n" + line.trace.rstrip("\n")
    return text


# --- per-event facts ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Fact:
    """One event's facts, shared by the renderers."""

    name: str
    severity: Severity
    message: str
    fields: tuple[Field, ...]
    scope: ScopeId | None = None
    component: str = ""


def _boot_outcome_word(kind: OutcomeKind) -> str:
    if kind is OutcomeKind.FAILED:
        return "failed"
    if kind is OutcomeKind.LEFT:
        return "warned"
    return "ok"


def _grab_message(status: GrabStatus) -> str:
    if status is GrabStatus.GRABBING:
        return "grabbing release"
    if status is GrabStatus.WOULD_GRAB:
        return "would grab release (dry run)"
    return "release already in qBittorrent"


def _names_text(releases: tuple[ReleaseLabel, ...]) -> str:
    return "; ".join(release.display for release in releases)


def _fields_pearlarr_started(event: PearlarrStarted) -> tuple[Field, ...]:
    fields: list[Field] = []
    if event.version:
        fields.append(Field("version", event.version))
    fields.append(Field("data_dir", event.data_dir))
    return tuple(fields)


def _fields_boot_finished(event: BootStepFinished) -> tuple[Field, ...]:
    fields: list[Field] = [Field("outcome", _boot_outcome_word(event.outcome))]
    if event.detail is not None:
        fields.append(Field("detail", event.detail))
    fields.append(Field("elapsed_s", event.elapsed_s))
    return tuple(fields)


def _fields_item_started(event: ItemStarted) -> tuple[Field, ...]:
    return (
        Field("arr", str(event.arr)),
        Field("index", event.index),
        Field("total", event.total),
        Field("name", event.title),
    )


def _fields_title_header(event: TitleHeader) -> tuple[Field, ...]:
    fields: list[Field] = [Field("title", event.title)]
    if event.anilist_id is not None:
        fields.append(Field("anilist_id", event.anilist_id))
    if event.coverage:
        fields.append(Field("coverage", event.coverage))
    if event.url:
        fields.append(Field("link", event.url))
    if event.incomplete:
        fields.append(Field("incomplete", True))
    return tuple(fields)


def _fields_release_skipped(event: ReleaseSkipped) -> tuple[Field, ...]:
    fields: list[Field] = [
        Field("group", event.group),
        Field("tracker", event.tracker),
        Field("reason", event.reason.name.lower()),
    ]
    if event.reason is SkipReason.PLACED_ELSEWHERE:
        fields.extend((Field("another_titles", event.counts.another_titles), Field("unplaced", event.counts.unplaced)))
    if event.url:
        fields.append(Field("link", event.url))
    return tuple(fields)


def _fields_grab_action(event: GrabAction) -> tuple[Field, ...]:
    fields: list[Field] = []
    if event.waiting_to_import:
        fields.append(Field("waiting_to_import", True))
    if event.groups:
        fields.append(Field("groups", "; ".join(group.display for group in event.groups)))
    if event.grabbed:
        fields.append(Field("grabbed", _names_text(event.grabbed)))
    if event.in_qbit:
        fields.append(Field("in_qbittorrent", _names_text(event.in_qbit)))
    return tuple(fields)


def _fields_row_finished(event: RowFinished) -> tuple[Field, ...]:
    fields: list[Field] = [Field("torrent", event.label)]
    if event.files is not None:
        fields.append(Field("files", event.files))
    left = event.left_for_hand_import
    if left.explained_by_order:
        lead, reason = hand_import_sentences(event.outcome, left)
        fields.append(Field("detail", f"{lead} {reason}."))
    if left.files:
        fields.append(Field("hand_import_files", "; ".join(hand_import_names(left.files))))
    fields.append(Field("waited_s", event.waited_s))
    return tuple(fields)


def _fields_wait_started(event: WaitStarted) -> tuple[Field, ...]:
    return (Field("wait_pass", event.kind.name.lower()), Field("total", event.total))


def _fields_wait_finished(event: WaitFinished) -> tuple[Field, ...]:
    return (
        Field("wait_pass", event.kind.name.lower()),
        Field("imported", event.imported),
        Field("in_progress", event.in_progress),
        Field("left", event.left),
        Field("failed", event.failed),
        Field("elapsed_s", event.elapsed_s),
    )


def _wait_progress_fact(event: WaitProgress) -> _Fact:
    """The "still waiting" progress line's pure facts. The grammar renderers decide WHEN."""

    counts = event.snapshot.counts()
    fields = (
        Field("downloading", counts[Phase.DOWNLOADING]),
        Field("importing", counts[Phase.IMPORTING]),
        Field("not_polled", counts[Phase.NOT_POLLED]),
        Field("elapsed_s", event.snapshot.elapsed_s),
    )
    return _Fact("wait_progress", Severity.INFO, "still waiting", fields, event.scope, "wait")


def _fields_summary_head(summary: ArrRunSummary) -> tuple[Field, ...]:
    tally = summary.tally
    fields: list[Field] = [Field("arr", str(summary.arr))]
    if summary.dry_run_note is not None:
        fields.append(Field("dry_run", True))
        fields.append(Field("note", summary.dry_run_note))
    fields.append(Field("checked", tally.checked))
    fields.append(Field("needs_action", len(tally.needs_action)))
    fields.append(Field("grabbed", summary.grabbed_count))
    if tally.held_by_cap:
        fields.append(Field("held_by_cap", tally.held_by_cap))
    if summary.wait_mode_on:
        for key, value in (
            ("downloading", tally.downloading),
            ("downloaded", tally.downloaded),
            ("imported", tally.imported),
        ):
            if value:
                fields.append(Field(key, value))
    fields.append(Field("up_to_date", tally.up_to_date))
    fields.append(Field("unchanged", tally.unchanged))
    for key, value in (
        ("no_mappings", tally.no_mappings),
        ("no_seadex_entry", tally.no_seadex_entry),
        ("seadex_unreachable", tally.seadex_unreachable),
        ("no_releases", tally.no_releases),
        ("unmonitored", tally.unmonitored),
    ):
        if value:
            fields.append(Field(key, value))
    fields.append(Field("warnings", summary.warnings))
    fields.append(Field("errors", summary.errors))
    if summary.elapsed_s is not None:
        fields.append(Field("elapsed_s", summary.elapsed_s))
    if summary.tip is not None:
        fields.append(Field("tip", str(summary.tip)))
    return tuple(fields)


def _fields_needs_action(row: NeedsActionRow) -> tuple[Field, ...]:
    fields: list[Field] = [Field("title", row.title or "(unknown title)")]
    if row.coverage:
        fields.append(Field("coverage", row.coverage))
    fields.append(Field("group", row.group))
    fields.append(Field("reason", row.reason))
    fields.append(Field("cause", str(row.cause)))
    if row.url:
        fields.append(Field("link", row.url))
    return tuple(fields)


def _fields_grabbed(row: GrabbedRow) -> tuple[Field, ...]:
    fields: list[Field] = [Field("title", row.title or "(unknown title)")]
    if row.coverage:
        fields.append(Field("coverage", row.coverage))
    fields.append(Field("group", row.group))
    if row.name:
        fields.append(Field("torrent", row.name))
    if row.url:
        fields.append(Field("link", row.url))
    return tuple(fields)


def _placement_fields(event: Diagnostic, open_scopes: OpenScopes) -> tuple[Field, ...]:
    # Ambient position is a guess. The line admits it (during=).
    during = open_scopes.during()
    if event.placed_by is PlacedBy.AMBIENT and during is not None:
        return (Field("during", during),)
    return ()


def _scope_fields(scope: ScopeId) -> tuple[Field, ...]:
    return (Field("kind", str(scope.kind)), Field("serial", scope.serial))


def _fields_paths_shown(event: PathsShown) -> tuple[Field, ...]:
    return (
        Field("data_dir", event.data_dir),
        Field("config", event.config),
        Field("cache", event.cache),
        Field("mappings_db", event.mappings_db),
        Field("log_dir", event.log_dir),
    )


def _fields_config_validated(event: ConfigValidated) -> tuple[Field, ...]:
    # "config_path" not "path": the json envelope reserves "path" for the scope path.
    migrated = event.migration_notes is not None
    fields: list[Field] = [Field("config_path", event.path), Field("migrated", migrated)]
    if event.migration_notes is not None:
        fields.append(Field("migration_notes", list[JsonValue](event.migration_notes)))
    fields.append(Field("sonarr_missing_keys", list[JsonValue](event.sonarr_missing_keys)))
    fields.append(Field("radarr_missing_keys", list[JsonValue](event.radarr_missing_keys)))
    fields.append(Field("qbit_configured", event.qbit_configured))
    return tuple(fields)


def _fields_config_migrated(event: ConfigMigrated) -> tuple[Field, ...]:
    return (
        Field("config_path", event.path),
        Field("backup_path", event.backup_path),
        Field("notes", list[JsonValue](event.notes)),
    )


def _fields_cache_stats(event: CacheStatsReported) -> tuple[Field, ...]:
    return (
        Field("entries", event.entries),
        Field("anilist_meta", event.anilist_meta),
        Field("sonarr_parse", event.sonarr_parse),
        Field("pending_imports", event.pending_imports),
        Field("guard_facts", event.guard_facts),
        Field("tvdb_orders", event.tvdb_orders),
        Field("scene_mappings", event.scene_mappings),
        Field("size_bytes", event.size_bytes),
    )


def _fact_of(event: Event, open_scopes: OpenScopes, severity: Severity) -> _Fact | None:
    """The exhaustive per-event table. None means the event has no rendered form."""

    match event:
        case PearlarrStarted():
            return _Fact("pearlarr_started", severity, "Pearlarr started", _fields_pearlarr_started(event), None, "run")
        case ScheduledRunStarted(number=number):
            return _Fact(
                "scheduled_run_started", severity, "scheduled run started", (Field("number", number),), None, "run"
            )
        case NextRunScheduled(at=at):
            # Seconds precision drops microseconds and keeps the offset, matching the json "time" key's shape.
            fields = (Field("at", at.isoformat(timespec="seconds")),)
            return _Fact("next_run_scheduled", severity, "next run scheduled", fields, None, "run")
        case ScopeOpened(scope=scope, label=label):
            fields = (*_scope_fields(scope), Field("label", label))
            return _Fact("scope_opened", severity, "scope opened", fields, None, "scope")
        case ScopeClosed(scope=scope):
            return _Fact("scope_closed", severity, "scope closed", _scope_fields(scope), None, "scope")
        case BootStepStarted() | BootStepProgressed() | WaitProgress():
            # WaitProgress has no per-event fact. The grammar renderers turn it into progress lines (throttled).
            return None
        case BootStepSlow(scope=scope):
            return _Fact("boot_step_slow", severity, "in progress", (), scope, "boot")
        case BootStepFinished(scope=scope):
            return _Fact("boot_step_finished", severity, "done", _fields_boot_finished(event), scope, "boot")
        case BootReady(elapsed_s=elapsed_s):
            return _Fact("boot_ready", severity, "ready", (Field("elapsed_s", elapsed_s),), None, "boot")
        case ScanStarted(arr=arr, total=total):
            fields = (Field("arr", str(arr)), Field("total", total))
            return _Fact("scan_started", severity, "starting", fields, None, "scan")
        case ItemStarted():
            return _Fact("item_started", severity, "item", _fields_item_started(event), None, "scan")
        case TitleHeader(scope=scope, state=state):
            return _Fact("title_header", severity, str(state), _fields_title_header(event), scope, "title")
        case TitleDetail(scope=scope, label=label, value=value, tail=tail):
            fields = (Field("note", tail),) if tail is not None else ()
            return _Fact("title_detail", severity, f"{label}: {value.text}", fields, scope, "title")
        case TitleRow(scope=scope, state=state, label=label):
            return _Fact("title_row", severity, str(state), (Field("title", label),), scope, "title")
        case ReleaseSkipped(scope=scope):
            return _Fact("release_skipped", severity, "release skipped", _fields_release_skipped(event), scope, "title")
        case GrabFailed(scope=scope, group=group, url=url, error=error):
            fields = (Field("group", group), Field("link", url), Field("error", error))
            return _Fact("grab_failed", severity, "grab failed", fields, scope, "title")
        case GrabAction(scope=scope, status=status):
            return _Fact("grab_action", severity, _grab_message(status), _fields_grab_action(event), scope, "title")
        case CapReached(cap=cap):
            return _Fact("cap_reached", severity, "torrent cap reached", (Field("cap", cap),), None, "run")
        case ScanFinished(arr=arr):
            return _Fact("scan_finished", severity, "scan finished", (Field("arr", str(arr)),), None, "scan")
        case ArrRunSummaryReady(summary=summary):
            return _Fact(
                "arr_run_summary", severity, "arr run complete", _fields_summary_head(summary), None, "summary"
            )
        case WaitStarted(scope=scope, kind=kind):
            return _Fact("wait_started", severity, kind.live_verb, _fields_wait_started(event), scope, "wait")
        case RowFinished(scope=scope, outcome=outcome):
            return _Fact("wait_row_finished", severity, outcome.word, _fields_row_finished(event), scope, "wait")
        case WaitFinished(scope=scope):
            return _Fact("wait_finished", severity, "complete", _fields_wait_finished(event), scope, "wait")
        case ArrRunFinished(arr=arr):
            return _Fact("arr_run_finished", severity, "arr run finished", (Field("arr", str(arr)),), None, "run")
        case Diagnostic(message=message, origin=origin):
            return _Fact("diagnostic", severity, message, _placement_fields(event, open_scopes), None, origin)
        case PathsShown():
            return _Fact("paths_shown", severity, "resolved paths", _fields_paths_shown(event), None, "cli")
        case StarterConfigWritten(path=path):
            return _Fact(
                "starter_config_written", severity, "starter config written", (Field("config_path", path),), None, "cli"
            )
        case ConfigValidated():
            return _Fact("config_validated", severity, "config valid", _fields_config_validated(event), None, "cli")
        case ConfigUpToDate(path=path):
            return _Fact("config_up_to_date", severity, "config up to date", (Field("config_path", path),), None, "cli")
        case ConfigMigrated():
            return _Fact("config_migrated", severity, "config migrated", _fields_config_migrated(event), None, "cli")
        case EffectiveConfigShown(path=path, config=config):
            fields = (Field("config_path", path), Field("config", config))
            return _Fact("effective_config_shown", severity, "effective config", fields, None, "cli")
        case CacheBackedUp(backup_path=backup_path):
            return _Fact(
                "cache_backed_up", severity, "cache backed up", (Field("backup_path", backup_path),), None, "cli"
            )
        case CacheRestored(backup_path=backup_path):
            return _Fact(
                "cache_restored", severity, "cache restored", (Field("backup_path", backup_path),), None, "cli"
            )
        case CacheRemoved(path=path):
            return _Fact("cache_removed", severity, "cache removed", (Field("cache_path", path),), None, "cli")
        case CacheStatsReported():
            return _Fact("cache_stats_reported", severity, "cache stats", _fields_cache_stats(event), None, "cli")
        case CacheIntegrityReported(result=result):
            return _Fact(
                "cache_integrity_reported", severity, "cache integrity", (Field("result", result),), None, "cli"
            )
    assert_never(event)


# Facts with no TEXT-line form: pure boundaries (the summary is the run-end marker), plus the effective-config
# document (its config object has no logfmt line).
_TEXT_SKIP: Final = frozenset({ScopeOpened, ScopeClosed, ScanFinished, ArrRunFinished, EffectiveConfigShown})
# Facts the JSON stream drops: the slow heads-up is for the text renderers only.
_JSON_SKIP: Final = frozenset({BootStepSlow})


def _scope_path_or(scope: ScopeId | None, open_scopes: OpenScopes, fallback: str) -> str:
    """The scope path for a handle-carried ScopeId, or the fixed component word."""

    if scope is not None:
        path = open_scopes.path_for(scope)
        if path is not None:
            return path
    return fallback


def _summary_row_lines(summary: ArrRunSummary) -> tuple[_Line, ...]:
    needs = tuple(
        _Line(Severity.WARNING, "summary", "needs action", _fields_needs_action(row))
        for row in summary.tally.needs_action
    )
    grabbed = tuple(_Line(Severity.INFO, "summary", "grabbed", _fields_grabbed(row)) for row in summary.tally.grabbed)
    return (*needs, *grabbed)


def _lines_of(event: Event, open_scopes: OpenScopes, severity: Severity) -> tuple[_Line, ...]:
    """The text grammar: the shared fact plus text-only decoration."""

    # Skip first: scope boundaries fire per title on both grammar renderers, so building their facts just to drop
    # them is pure hot-path waste.
    if type(event) in _TEXT_SKIP:
        return ()
    fact = _fact_of(event, open_scopes, severity)
    if fact is None:
        return ()
    where = _scope_path_or(fact.scope, open_scopes, fact.component)
    trace = event.trace.plain if isinstance(event, Diagnostic) and event.trace is not None else None
    head = _Line(fact.severity, where, fact.message, fact.fields, trace)
    if isinstance(event, ArrRunSummaryReady):
        return (head, *_summary_row_lines(event.summary))
    return (head,)


def _json_of(event: Event, open_scopes: OpenScopes, iso: str, severity: Severity) -> dict[str, JsonValue] | None:
    """The json shape: the shared fact plus json-only decoration, stable key order."""

    fact = _fact_of(event, open_scopes, severity)
    if fact is None or type(event) in _JSON_SKIP:
        return None
    payload: dict[str, JsonValue] = {
        "schema_version": JSON_SCHEMA_VERSION,
        "time": iso,
        "event": fact.name,
        "level": fact.severity.name,
        "message": fact.message,
    }
    # What [where] is built from: always present, so `replay` can reconstruct the [where] without per-event knowledge.
    payload["component"] = fact.component
    if isinstance(event, Diagnostic):
        payload["origin"] = event.origin
    if fact.scope is not None:
        path = open_scopes.path_for(fact.scope)
        if path is not None:
            payload["path"] = path
    for field in fact.fields:
        payload[field.key] = field.value
    if isinstance(event, ArrRunSummaryReady):
        tally = event.summary.tally
        payload["needs_action_records"] = [
            dict[str, JsonValue](_fields_needs_action(row)) for row in tally.needs_action
        ]
        payload["grabbed_records"] = [dict[str, JsonValue](_fields_grabbed(row)) for row in tally.grabbed]
    if isinstance(event, Diagnostic) and event.trace is not None:
        payload["exc"] = event.trace.plain
    return payload


# Envelope keys. Everything else in the object becomes the k=v tail.
_ENVELOPE_KEYS: Final = frozenset(
    {"schema_version", "time", "event", "level", "message", "component", "origin", "path", "exc"},
)


def _reformat_iso(iso: str) -> str | None:
    """The grammar's `ts` for an ISO-8601 `time` value, or None when it can't be parsed."""

    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return parsed.strftime(TS_FORMAT)


def _envelope_where(payload: dict[str, JsonValue], event: str) -> str:
    """The [where] text: `path`, else `component`, else `origin`, else the event name."""

    for key in ("path", "component", "origin"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return event


def render_envelope_line(payload: dict[str, JsonValue]) -> str | None:
    """Render one JSON envelope back to a `ts LEVEL [where] message k=v` text line.

    None when `time`, `level`, `message`, or `event` is missing, non-string, or unparseable.
    """

    time_value = payload.get("time")
    level = payload.get("level")
    message = payload.get("message")
    event = payload.get("event")
    if not (
        isinstance(time_value, str) and isinstance(level, str) and isinstance(message, str) and isinstance(event, str)
    ):
        return None
    ts = _reformat_iso(time_value)
    if ts is None:
        return None

    parts = [ts, level]
    where = _envelope_where(payload, event)
    if where:
        parts.append(f"[{_flat(where)}]")
    parts.append(_flat(message))
    fields = tuple(Field(key, value) for key, value in payload.items() if key not in _ENVELOPE_KEYS)
    if fields:
        parts.append(_logfmt(fields))
    text = " ".join(parts)
    exc = payload.get("exc")
    if isinstance(exc, str):
        # The traceback is the sole multi-line form, appended exactly as `_render_line` does.
        text += "\n" + exc.rstrip("\n")
    return text


# --- the renderers --------------------------------------------------------------------


@final
class _PerSecondMemo:
    """Caches one formatted timestamp per whole second."""

    __slots__ = ("_fmt", "_memo")

    def __init__(self, fmt: Callable[[datetime], str]) -> None:
        self._fmt = fmt
        self._memo: tuple[int, str] = (-1, "")

    def format(self, when: float) -> str:
        second = int(when)
        if self._memo[0] != second:
            self._memo = (second, self._fmt(datetime.fromtimestamp(when)))
        return self._memo[1]


class _LineRenderer(Renderer):
    """The shared renderer base class: admission, scope path tracking, per-second timestamps."""

    def __init__(self) -> None:
        self._open_scopes = OpenScopes()
        self._threshold: int = int(Severity.INFO)

    @override
    def handle(self, event: Event, when: float) -> None:
        severity = severity_of(event)
        try:
            if self._admits(event):
                self._render(event, when, severity)
        finally:
            self._open_scopes.apply(event)

    @override
    def begin_run(self) -> None:
        self._open_scopes.reset()
        self._turn_over()

    @override
    def set_level(self, level: int) -> None:
        # The raw configured level: the INFO floor is rich-console-only.
        self._threshold = level

    @override
    def close(self) -> None:
        pass

    def _admits(self, event: Event) -> bool:
        return self.writes_file_only or not (isinstance(event, Diagnostic) and event.file_only)

    def _render(self, event: Event, when: float, severity: Severity) -> None:
        raise NotImplementedError

    def _turn_over(self) -> None:
        pass


class _GrammarRenderer(_LineRenderer):
    """The base class plus the text grammar, with line-granular admission."""

    def __init__(self) -> None:
        super().__init__()
        self._progress_line_throttle = ProgressLineThrottle()
        self._ts = _PerSecondMemo(lambda dt: dt.strftime(TS_FORMAT))

    @override
    def begin_run(self) -> None:
        self._progress_line_throttle.reset()
        super().begin_run()

    @override
    def _render(self, event: Event, when: float, severity: Severity) -> None:
        if isinstance(event, WaitStarted):
            self._progress_line_throttle.start(event.progress_line_s)
        if isinstance(event, WaitProgress):
            lines = self._progress_lines(event)
        else:
            lines = _lines_of(event, self._open_scopes, severity)
        kept = tuple(line for line in lines if line.severity >= self._threshold)
        if not kept:
            return
        ts = self._ts.format(when)
        text = "\n".join(_render_line(line, ts) for line in kept) + "\n"
        self._write(text)

    def _progress_lines(self, event: WaitProgress) -> tuple[_Line, ...]:
        """The stateful throttle consult. The cadence advances regardless of level."""

        if not self._progress_line_throttle.fire(event.snapshot.elapsed_s):
            return ()
        fact = _wait_progress_fact(event)
        where = _scope_path_or(fact.scope, self._open_scopes, fact.component)
        return (_Line(fact.severity, where, fact.message, fact.fields),)

    def _write(self, text: str) -> None:
        raise NotImplementedError


@final
class PlainRenderer(_GrammarRenderer):
    """Plain stdout: the file grammar on the console."""

    def __init__(self, stream: TextIO) -> None:
        super().__init__()
        self._stream = stream

    @override
    def _write(self, text: str) -> None:
        self._stream.write(text)
        self._stream.flush()


def _mtime_or_epoch(path: str) -> float:
    # A backup vanishing between glob and stat must not abort the prune.
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


@final
class FileLogRenderer(_GrammarRenderer):
    """The structured log file: dated per-run backups plus age-based retention.

    A reopen after close appends. Only a pending rotation truncates.
    """

    writes_file_only: ClassVar[bool] = True

    def __init__(self, log_dir: str) -> None:
        super().__init__()
        self._dir = log_dir
        self._file: TextIO | None = None
        self._rotate_due = False

    @property
    def path(self) -> str:
        return os.path.join(self._dir, f"{LOG_NAME}.log")

    def probe(self) -> None:
        """Fail fast (OSError) if the log file can't be appended, leaving no file behind."""

        os.makedirs(self._dir, exist_ok=True)
        existed = os.path.isfile(self.path)
        with open(self.path, "a", encoding="utf-8"):
            pass
        if not existed:
            os.remove(self.path)

    @override
    def close(self) -> None:
        self._close_file()

    @override
    def _turn_over(self) -> None:
        self._close_file()
        self._rotate_due = True

    @override
    def _write(self, text: str) -> None:
        stream = self._open_if_needed()
        stream.write(text)
        stream.flush()

    def _open_if_needed(self) -> TextIO:
        if self._file is None:
            os.makedirs(self._dir, exist_ok=True)
            if self._rotate_due:
                self._rotate()
                self._rotate_due = False
                mode = "w"
            else:
                mode = "a"
            self._file = open(self.path, mode, encoding="utf-8")
        return self._file

    def _close_file(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

    def _rotate(self) -> None:
        # Named after the run that wrote it (the file's own mtime), not a cascade slot.
        # A same-second collision falls through to a numeric suffix.
        if not os.path.isfile(self.path):
            return
        stamp = datetime.fromtimestamp(os.path.getmtime(self.path)).strftime(_BACKUP_STAMP_FORMAT)
        target = os.path.join(self._dir, f"{LOG_NAME}.log.{stamp}")
        suffix = 0
        while os.path.exists(target):
            suffix += 1
            target = os.path.join(self._dir, f"{LOG_NAME}.log.{stamp}.{suffix}")
        os.replace(self.path, target)
        self._enforce_backstop()

    def _backup_paths(self) -> list[str]:
        # glob.escape: a data dir containing [ ] * ? must not silently match nothing.
        return glob.glob(os.path.join(glob.escape(self._dir), f"{LOG_NAME}.log.*"))

    def _enforce_backstop(self) -> None:
        # Retention days may never be applied, so cap the backup count independently.
        backups = sorted(self._backup_paths(), key=_mtime_or_epoch)
        excess = len(backups) - _BACKSTOP_MAX_BACKUPS
        for path in backups[: max(excess, 0)]:
            with contextlib.suppress(OSError):
                os.remove(path)

    def apply_retention_days(self, days: int) -> None:
        """Delete dated backups older than `days` days, best-effort per file."""

        cutoff = time.time() - days * 86400
        for path in self._backup_paths():
            with contextlib.suppress(OSError):
                if os.path.getmtime(path) < cutoff:
                    os.remove(path)


@final
class JsonRenderer(_LineRenderer):
    """One JSON object per event: stable key order, local time with its UTC offset."""

    def __init__(self, stream: TextIO) -> None:
        super().__init__()
        self._stream = stream
        self._iso = _PerSecondMemo(lambda dt: dt.astimezone().isoformat(timespec="seconds"))

    @override
    def _render(self, event: Event, when: float, severity: Severity) -> None:
        if self._effective(event, severity) < self._threshold:
            return
        payload = _json_of(event, self._open_scopes, self._iso.format(when), severity)
        if payload is not None:
            self._stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._stream.flush()

    @staticmethod
    def _effective(event: Event, severity: Severity) -> Severity:
        if isinstance(event, ArrRunSummaryReady):
            summary = event.summary
            if summary.tally.needs_action or summary.errors:
                return max(severity, Severity.WARNING)
        return severity
