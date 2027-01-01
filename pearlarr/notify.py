"""Discord notifier: build the typed embeds and post the notifications.

`Notifier` owns the Discord webhook - building the grab embed from a
`GrabNotice` and the wait-complete summary embed (plus a generic
outbound webhook POST of the wait report). It's gated on a configured url.
With none, every push is a no-op.
"""

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import httpx
from seadex import EntryRecord

from .config import Arr
from .coverage import coverage_keys, coverage_string
from .discord import (
    COLOR_DEFERRED,
    COLOR_FAILED,
    COLOR_GRAB,
    COLOR_SUCCESS,
    MAX_FIELD_VALUE_LEN,
    DiscordEmbed,
    EmbedField,
    discord_push,
)
from .file_names import natural_key
from .output import hub_warn
from .output.console_text import count_noun, human_bytes, long_duration
from .output.wait_lines import hand_import_names, hand_import_sentences
from .pending_import import display_label_of
from .releases import EpisodeKey, Release, SeadexDict
from .torrent_service import AddStatus, GrabResult
from .wait_types import OutcomeKind
from .wait_view import WaitOutcomeRow, WaitResult
from .web_client import failure_detail

# Arr logos for the grab embed's author line: the icon marks which arr the
# grab ran for (the webhook's own avatar already carries the SeaDex identity).
_SONARR_ICON = "https://raw.githubusercontent.com/Sonarr/Sonarr/develop/Logo/512.png"
_RADARR_ICON = "https://raw.githubusercontent.com/Radarr/Radarr/develop/Logo/512.png"

# Cap the comma-separated "Replacing" list so its inline field stays one short
# row. The remainder collapses into a trailing "… +N more".
_MAX_REPLACING = 3

# Taste limit for the SeaDex notes blockquote (the 1024 field-value clamp is
# the hard backstop). Truncation lands on a word boundary.
_MAX_NOTES_LEN = 400

# Minimum spacing between consecutive Discord pushes (webhook rate limiting).
_PUSH_SPACING_S = 1.0

# Longest 429 Retry-After worth blocking the run for. Anything above skips the
# retry and drops the notification instead.
_MAX_RETRY_AFTER_S = 5.0


def _retry_after_seconds(exc: httpx.HTTPError) -> float:
    """The 429's Retry-After header in seconds (int or float string), default 1.0."""

    header = exc.response.headers.get("Retry-After") if isinstance(exc, httpx.HTTPStatusError) else None
    if header is None:
        return 1.0
    try:
        return max(float(header), 0.0)
    except ValueError:
        return 1.0


def _wait_color(result: WaitResult) -> int:
    """The summary accent: red if anything failed, orange if any were left, else green."""

    if result.failed > 0:
        return COLOR_FAILED
    if result.left > 0:
        return COLOR_DEFERRED
    return COLOR_SUCCESS


def _as_the_wait_ended(rows: Sequence[WaitOutcomeRow]) -> list[WaitOutcomeRow]:
    """The rows, each still needing only the episodes no other torrent of its release imported.

    A row says what was needed when its torrent finished, and the others can import some of that later in the wait.
    """

    imported: defaultdict[str, set[EpisodeKey]] = defaultdict(set)
    for row in rows:
        if row.outcome.kind is OutcomeKind.IMPORTED and len(row.coverages) == 1:
            imported[row.name].update(coverage_keys(row.coverages[0]) or ())
    return [replace(row, left_for_hand_import=row.left_for_hand_import.without(imported[row.name])) for row in rows]


def _says(row: WaitOutcomeRow) -> str:
    """What a summary row says after its label: nothing for an import, else what is still needed and why."""

    if row.outcome.kind is OutcomeKind.IMPORTED:
        return ""
    still_needed, reason = hand_import_sentences(row.outcome, row.left_for_hand_import)
    return f"{still_needed}\n{reason}:" if still_needed else row.outcome.detail


@dataclass(frozen=True, slots=True)
class _WaitEntry:
    """A section's rows that say the same, said once (`_wait_entries`)."""

    label: str
    """The rows' name and the episodes they cover together, or for rows that keep their label, that label."""
    says: str
    """What the rows say after their label (`_says`)."""
    torrents: int
    files: tuple[str, ...]
    """The files the rows left for a hand import, a line each."""

    @property
    def lead(self) -> str:
        """The label, with how many torrents when it stands for more than one, then what they say."""

        label = self.label if self.torrents == 1 else f"{self.label} · {self.torrents} torrents"
        return f"{label} - {self.says}" if self.says else label


def _wait_entries(rows: Sequence[WaitOutcomeRow]) -> list[_WaitEntry]:
    """A section's rows as entries, in order of their labels.

    Rows of one name that say the same, each with one coverage that reads back (`coverage_keys`), are one entry over
    the episodes they cover together. Every other row keeps its label, and those of one label that say the same are
    one entry. Entries of one label keep the order their first rows came in.
    """

    joined: dict[tuple[str, str], tuple[list[WaitOutcomeRow], list[EpisodeKey]]] = {}
    kept: dict[tuple[str, str], list[WaitOutcomeRow]] = {}
    for row in rows:
        # A torrent's several coverages can be on several series, whose numbers don't add up.
        episodes = coverage_keys(row.coverages[0]) if len(row.coverages) == 1 else None
        if episodes is None:
            kept.setdefault((row.label, _says(row)), []).append(row)
        else:
            group, covered = joined.setdefault((row.name, _says(row)), ([], []))
            group.append(row)
            covered += episodes
    entries = [
        *(
            _WaitEntry(display_label_of(name, (coverage_string(covered),)), says, len(group), _file_lines(group))
            for (name, says), (group, covered) in joined.items()
        ),
        *(_WaitEntry(label, says, len(group), _file_lines(group)) for (label, says), group in kept.items()),
    ]
    return sorted(entries, key=lambda entry: natural_key(entry.label.casefold()))


def _file_lines(rows: Sequence[WaitOutcomeRow]) -> tuple[str, ...]:
    """The files the rows left for a hand import, the likeliest first, each part by name so episode 2 is before 10.

    The rows say the same (`_says`), so the first row's episodes still needed are every row's.
    """

    files = sorted((file for row in rows for file in row.left_for_hand_import.files), key=lambda f: natural_key(f.name))
    left = replace(rows[0].left_for_hand_import, files=tuple(files))
    # Discord strips leading whitespace and reads `_`, `*`, `[` as markdown, so each name goes in backticks.
    return tuple(hand_import_names(left.likeliest_first, quote="`"))


@dataclass(frozen=True, slots=True)
class _Line:
    """A line of a summary section, and the line the section ends on when it stops just before it."""

    text: str
    left_out: str
    """What the section leaves out from here on, as a "… +N more" line."""


def _left_out(files: int, torrents: int) -> str:
    """A cut section's last line: the files it didn't list of the entry it stopped in, then the torrents after.

    Files and torrents are counted apart, since one torrent can leave many files. A count of torrents alone goes
    without its noun, as the section's name counts torrents too.
    """

    if not files:
        return f"… +{torrents} more"
    more_files = f"+{count_noun(files, 'more file')}"
    if not torrents:
        return f"… {more_files}"
    return f"… {more_files} · +{count_noun(torrents, 'more torrent')}"


def _section_lines(entries: Sequence[_WaitEntry]) -> list[_Line]:
    """Each entry's lead, then each of its files. The reason files are left for a hand import stays with its lead."""

    lines: list[_Line] = []
    unlisted = sum(entry.torrents for entry in entries)
    for entry in entries:
        lines.append(_Line(entry.lead, _left_out(0, unlisted)))
        unlisted -= entry.torrents
        files = entry.files
        lines += (_Line(name, _left_out(len(files) - n, unlisted)) for n, name in enumerate(files))
    return lines


def _field_sizes(room: int) -> tuple[int, int]:
    """A section's two field sizes: Discord's limit for one field each, within the room the embed has left.

    Two, so a long section can't crowd the ones after it out of the embed.
    """

    first = min(MAX_FIELD_VALUE_LEN, room)
    return first, min(MAX_FIELD_VALUE_LEN, room - first)


def _fits(lines: Sequence[str], text: str, size: int) -> bool:
    """Whether `text` fits on a line of its own after `lines`, within `size` characters."""

    return len("\n".join((*lines, text))) <= size


def _fit(lines: Sequence[_Line], sizes: Sequence[int]) -> list[str]:
    """A section's field values: its lines in order, whole, each value within its size.

    The lines run on into the next field when one won't fit whole. When the last field fills, the section ends on
    the line that counts what it left out, after as many lines as leave room for it. A line longer than a field
    fits none, so the section ends there on that count.
    """

    fields: list[list[str]] = [[] for _ in sizes]
    at = shown = 0
    while shown < len(lines) and at < len(fields):
        if _fits(fields[at], lines[shown].text, sizes[at]):
            fields[at].append(lines[shown].text)
            shown += 1
        else:
            at += 1
    if shown < len(lines):
        last = fields[-1]
        while last and not _fits(last, lines[shown].left_out, sizes[-1]):
            last.pop()
            shown -= 1
        last.append(lines[shown].left_out)
    return ["\n".join(field) for field in fields if field]


@dataclass(frozen=True, slots=True)
class GrabNotice:
    """Everything one grab notification renders, resolved by the grab pipeline."""

    arr: Arr
    arr_title: str
    title_name: str
    """The title's display name (AniList's when it resolved), the embed's title."""
    entry: EntryRecord
    """The SeaDex entry whole (url / notes / comparisons / incomplete flag)."""
    thumb_url: str | None
    banner_url: str | None
    replaced_groups: tuple[str, ...]
    """The existing arr release groups this grab is replacing (the "Replacing" field).
    The caller passes them clean, so the notifier renders them verbatim."""
    seadex_dict: SeadexDict
    results: Sequence[GrabResult]
    """The torrent-client grab results, so the embed can label a group whose releases
    were already in the client accordingly rather than claiming a fresh grab."""
    failed_groups: frozenset[str]
    """Groups whose add failed at the client (contained, retried next run) - a
    failed add produces no result, so the label needs the explicit note."""
    coverage: str


def _md_escape(text: str) -> str:
    """Backslash-escape Discord markdown so free-form text renders literally.

    The backslash escapes first so the escapes just added aren't re-escaped.
    """

    for ch in "\\`*_~|>[]":
        text = text.replace(ch, "\\" + ch)
    return text


def _arr_title_redundant(arr_title: str, title_name: str) -> bool:
    """True when the Arr's series name repeats what the title's name already says.

    The two are near-duplicates for most titles: identical up to case or
    apostrophe style, or the title's name extends the Arr's with a season
    suffix ("Show Season 2" vs "Show"). The embed shows the Arr's series name
    only when it adds information. The prefix must end on a word boundary so a
    merely shared beginning ("Showtime") still counts as informative.
    """

    def normalized(title: str) -> str:
        return title.replace("’", "'").replace("‘", "'").casefold().strip()

    arr, title = normalized(arr_title), normalized(title_name)
    return title.startswith(arr) and (len(title) == len(arr) or not title[len(arr)].isalnum())


def _notes_block(notes: str) -> str:
    """The SeaDex entry notes as one blockquote - the "why this release" line.

    Notes are plain text. They are NOT markdown-escaped (a stray emphasis is
    cosmetic, mangled escape backslashes are worse). Blank lines drop so the
    quote stays one block. Overlong notes truncate on a word boundary.
    """

    text = notes.strip()
    if not text:
        return ""
    if len(text) > _MAX_NOTES_LEN:
        cut = text[:_MAX_NOTES_LEN]
        if not text[_MAX_NOTES_LEN].isspace() and not cut[-1].isspace():
            # A word straddles the cut: drop the partial word (a whitespace-free
            # prefix has nothing to split and stays whole).
            cut = cut.rsplit(maxsplit=1)[0]
        text = cut.rstrip() + " …"
    return "\n".join("> " + line for line in text.splitlines() if line.strip())


def _grab_notes(notice: GrabNotice) -> str:
    """The trailing notes stack: subtitle, entry notes, comparison links, caveats.

    The Arr's series name appears as a muted `-#` subtext byline only when it
    adds information over the title's name. Each piece is omitted when it has
    nothing to say.
    """

    parts: list[str] = []
    if not _arr_title_redundant(notice.arr_title, notice.title_name):
        parts.append(f"-# {_md_escape(notice.arr_title)}")
    if notes := _notes_block(notice.entry.notes):
        parts.append(notes)
    # The lib's lax comparison parse can yield an empty segment. A blank url
    # would render a broken [Comparison N]() link, so filter falsy first.
    if comparisons := tuple(c for c in notice.entry.comparisons if c):
        single = len(comparisons) == 1
        parts.append(
            " · ".join(f"[Comparison{'' if single else f' {i}'}]({url})" for i, url in enumerate(comparisons, start=1)),
        )
    if notice.entry.is_incomplete:
        parts.append("*Entry marked incomplete on SeaDex*")
    return "\n".join(parts)


def _release_line(item: Release) -> str:
    """One release's line: the tracker link plus size/audio/provenance markers."""

    parts = [f"[{item.tracker.value}]({item.url})"]
    if item.file_sizes:
        parts.append(human_bytes(sum(item.file_sizes)))
    if item.files:
        parts.append(count_noun(len(item.files), "file"))
    if item.is_dual_audio:
        parts.append("dual audio")
    if item.is_fallback:
        parts.append("fallback")
    if item.is_upgrade:
        parts.append("upgrade")
    return " · ".join(parts)


class _GroupBlock(NamedTuple):
    """One group's rendered grab: the outcome label, the group name, the release lines."""

    label: str
    group: str
    body: str


def _group_blocks(notice: GrabNotice) -> list[_GroupBlock]:
    """One block per group with anything to grab.

    The label reflects what actually happened at the torrent client: "Grabbed"
    when anything was added, "Already in qBittorrent" when every acted release was
    already there, "Failed" when an add errored (contained, retried next run),
    "Skipped" when none of its releases were attempted. Tags trail the release
    lines as muted subtext.
    """

    outcome_by_group = {r.group: r.outcome for r in notice.results}
    blocks: list[_GroupBlock] = []
    for srg, group_releases in notice.seadex_dict.items():
        release_lines = [_release_line(u) for u in group_releases.releases.values() if u.to_grab]
        if not release_lines:
            continue
        if group_releases.tags:
            release_lines.append("-# " + " · ".join(sorted(str(tag) for tag in group_releases.tags)))

        add_outcome = outcome_by_group.get(srg)
        if add_outcome is AddStatus.ADDED:
            label = "Grabbed"
        elif add_outcome is AddStatus.ALREADY_IN_QBIT:
            label = "Already in qBittorrent"
        elif srg in notice.failed_groups:
            label = "Failed"
        else:
            label = "Skipped"
        blocks.append(_GroupBlock(label, srg, "\n".join(release_lines)))
    return blocks


def _meta_fields(notice: GrabNotice) -> list[EmbedField]:
    """The short metadata pair, rendered side by side: coverage + replaced groups."""

    fields: list[EmbedField] = []
    if notice.coverage:
        fields.append(EmbedField(name="Episodes", value=notice.coverage, inline=True))
    if current := notice.replaced_groups:
        replaced = list(current[:_MAX_REPLACING])
        if len(current) > _MAX_REPLACING:
            replaced.append(f"… +{len(current) - _MAX_REPLACING} more")
        fields.append(EmbedField(name="Replacing", value=", ".join(replaced), inline=True))
    return fields


def _grab_embed(notice: GrabNotice) -> DiscordEmbed:
    """The grab embed: the title's name (AniList, else the arr's) and AniList art framing the grabbed releases.

    A single-group grab (the common case) reads as one compact card: its releases
    go in the description directly under the embed title, markdown intact. Several
    groups each keep a full-width field. Either way the episodes/replacing
    pair follows side by side and the notes stack trails headerless.
    """

    blocks = _group_blocks(notice)
    description = ""
    fields: list[EmbedField] = []
    if len(blocks) == 1:
        [block] = blocks
        description = f"**{block.label} · `{block.group}`**\n{block.body}"
    else:
        fields += (EmbedField(name=f"{b.label} · {b.group}", value=b.body) for b in blocks)
    fields += _meta_fields(notice)
    if notes := _grab_notes(notice):
        fields.append(EmbedField(name="", value=notes))
    return DiscordEmbed(
        author_name=f"{notice.arr.capitalize()} · SeaDex grab",
        title=notice.title_name,
        color=COLOR_GRAB,
        url=notice.entry.url or None,
        description=description,
        fields=tuple(fields),
        thumb_url=notice.thumb_url,
        image_url=notice.banner_url,
        author_icon_url=_SONARR_ICON if notice.arr is Arr.SONARR else _RADARR_ICON,
    )


class Notifier:
    """Builds Discord embeds and posts grab + wait-complete notifications."""

    def __init__(
        self,
        *,
        discord_url: str | None,
        webhook_url: str | None = None,
        web: httpx.Client,
    ) -> None:
        """Configure the notifier.

        Args:
            discord_url: Discord webhook url, or None to disable.
            webhook_url: A generic outbound webhook POSTed the
                wait-complete report JSON (ntfy/gotify/Home-Assistant), or None.
            web: The shared web client every POST goes through.
        """

        self.discord_url = discord_url
        self.webhook_url = webhook_url
        self.web = web
        # Monotonic instant of the last Discord POST, for burst pacing.
        self._last_push: float | None = None

    @property
    def enabled(self) -> bool:
        """True when a Discord webhook is configured (and not disabled by a bad-webhook 4xx)."""

        return self.discord_url is not None

    def push_grab(self, notice: GrabNotice) -> bool:
        """Post a grab notification: the title's name (AniList, else the arr's) linking to the SeaDex entry.

        The author line names the event ("Sonarr · SeaDex grab") under the
        arr's logo. A single-group grab carries its releases in the
        description, a multi-group grab stacks one field per group. The
        AniList art frames it (cover thumbnail + wide banner).
        """

        return self._push(_grab_embed(notice))

    def push_wait_summary(self, *, arr: Arr, result: WaitResult) -> bool:
        """Post the wait-pass outcome to Discord and/or the generic webhook.

        A no-op (returns False) when nothing waited or no url is configured. The
        caller already gates on `wait_notify` and swallows any error, so this
        can never abort the end-of-run cache save. `arr` names the wait pass in
        the title.
        """

        if result.waited == 0:
            return False
        elapsed = long_duration(result.elapsed_s)
        embed = DiscordEmbed(
            author_name="Pearlarr",
            title=f"{arr.capitalize()} wait complete",
            color=_wait_color(result),
            description=f"{result.imported} imported · {result.left} left · {result.failed} failed · {elapsed}",
        )
        posted = self._push(replace(embed, fields=self._wait_fields(result, room=embed.field_room)))
        if self.webhook_url is not None:
            posted = self._post_webhook(arr, result, self.webhook_url) or posted
        return posted

    @staticmethod
    def _wait_fields(result: WaitResult, *, room: int) -> tuple[EmbedField, ...]:
        """A section per outcome kind (imported / left / failed), if any, its name counting its torrents.

        Imported rows list just the label. Left and failed rows carry the outcome's human detail (the reason the
        torrent didn't import) and any file left for a hand import. Rows that say the same are said once
        (`_wait_entries`). A section runs on into a second field with no name, which Discord shows with no header.
        `room` is what the embed's total leaves for the fields, and three sections of two full fields would pass
        it, so each section fits in what the ones before it left.
        """

        sections = (
            (OutcomeKind.IMPORTED, "Imported"),
            (OutcomeKind.LEFT, "Left for the next run"),
            (OutcomeKind.FAILED, "Failed"),
        )
        fields: list[EmbedField] = []
        ended = _as_the_wait_ended(result.rows)
        for kind, title in sections:
            rows = [r for r in ended if r.outcome.kind is kind]
            if not rows:
                continue
            name = f"{title} ({len(rows)})"
            first, *more = _fit(_section_lines(_wait_entries(rows)), _field_sizes(room - len(name)))
            section = [EmbedField(name, first), *(EmbedField("", value) for value in more)]
            room -= sum(len(field.name) + len(field.value) for field in section)
            fields += section
        return tuple(fields)

    def _post_webhook(self, arr: Arr, result: WaitResult, url: str) -> bool:
        """POST the report JSON to the generic webhook, warning and swallowing request errors."""

        payload = {
            "arr": str(arr),
            "imported": result.imported,
            "left": result.left,
            "failed": result.failed,
            "elapsed_s": result.elapsed_s,
            "rows": [{"label": r.label, "outcome": r.outcome.name, "word": r.outcome.word} for r in result.rows],
        }
        try:
            self.web.post(url, json=payload, timeout=10)
        except httpx.HTTPError as exc:
            hub_warn(f"Wait-report webhook POST failed ({failure_detail(exc)}) - check notifications.wait_webhook_url")
            return False
        return True

    def _pace(self) -> None:
        """Keep burst pushes >= 1s apart and stamp this push's instant.

        Sleeps only when a prior push happened under the spacing ago, so a
        single (or final) push never pays a trailing idle second.
        """

        now = time.monotonic()
        if self._last_push is not None:
            remaining = _PUSH_SPACING_S - (now - self._last_push)
            if remaining > 0:
                time.sleep(remaining)
                now = time.monotonic()
        self._last_push = now

    def _push(self, embed: DiscordEmbed) -> bool:
        """Post one embed to the configured Discord webhook.

        A no-op (returns False) when no webhook is configured. A request failure
        is contained here (warn, return False): a notification failure must never
        abort a grab or skip the cache update at the end. A 4xx means the webhook
        itself is bad (e.g. deleted -> 404), so Discord pushes are disabled for
        the rest of the run instead of warning once per grab - EXCEPT a 429,
        which is Discord throttling a healthy webhook (a burst can outrun the 1s
        pacing): a short Retry-After is slept out and the push retried once, and
        only a push dropped for real warns, per push, without disabling anything.
        """

        if self.discord_url is None:
            return False

        self._pace()
        try:
            discord_push(url=self.discord_url, embed=embed, client=self.web)
        except httpx.HTTPError as exc:
            detail = failure_detail(exc)
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            if status == 429:
                return self._retry_rate_limited(url=self.discord_url, embed=embed, exc=exc)
            if status is not None and 400 <= status < 500:
                self.discord_url = None
                hub_warn(
                    f"Discord notification failed ({detail}) - disabling Discord notifications "
                    f"for this run - check notifications.discord_url"
                )
            else:
                hub_warn(f"Discord notification failed ({detail}) - check notifications.discord_url")
            return False
        return True

    def _retry_rate_limited(self, *, url: str, embed: DiscordEmbed, exc: httpx.HTTPError) -> bool:
        """Honor a 429's Retry-After with one retry, or drop the push truthfully.

        A 429 is Discord throttling a healthy webhook, not a bad one, so pushes
        stay enabled and the config is never blamed. A short Retry-After
        (<= 5s) is slept out and the push retried once. A longer one - or a
        retry that fails too - drops THIS notification and says so.
        """

        delay = _retry_after_seconds(exc)
        if delay <= _MAX_RETRY_AFTER_S:
            time.sleep(delay)
            try:
                discord_push(url=url, embed=embed, client=self.web)
            except httpx.HTTPError as retry_exc:
                exc = retry_exc
            else:
                return True
        hub_warn(
            f"Discord notification failed ({failure_detail(exc)}) - rate limited by Discord - "
            f"this notification was dropped"
        )
        return False
