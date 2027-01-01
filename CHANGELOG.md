# Changelog

All notable, user-observable changes to Pearlarr are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Pearlarr is a fork of [bbtufty/seadexarr](https://github.com/bbtufty/seadexarr). Everything up to and including 0.9.0 is inherited upstream history.

## [Unreleased]

## [1.6.4] - 2027-01-01

### Fixed

- The Discord wait summary says which episodes are still missing when a torrent leaves files for a hand import. When only specials are missing, the files marked as specials ("OVA", "OAD", "SP1", "S00E01", "12.5") are listed first, there and in the console. Before, files went by name alone, so a long season pack's specials could be the ones counted as "+15 more files".
- The Discord wait summary says a title's torrents from one group that ended the same way on one line, over the episodes they cover together, such as `S01 E01-E11 · 11 torrents`. Before, each torrent that covered its own episodes had its own line.
- A Sonarr or Radarr that writes no history for about a month no longer has every run check every cached title again. Before, once its newest history record was about 29 days old, each run said "history gap - checking every title again" and did, until the arr wrote its next history record, though no run had been missed. A real gap, about a month without a full run or a cache restored from that far back, still has the next run check every title once. An arr already in that state is checked once more by the first run after upgrading.

## [1.6.3] - 2026-11-27

### Fixed

- A file named by number alone is placed when its series title is one the run knows with the words split another way, such as "Akujo dewa" in the file's name for AniList's "Akujo de wa". Before, a release named that way was left for a hand import with "no file was placed on an episode". The first run after upgrading re-checks every cached title once and says so, and it places such a release that is still waiting from an earlier version.
- The Discord wait summary says a release's torrents once. Torrents of one release with the same outcome share a line that says how many there are, with the files they left for a hand import listed under it. Torrents are listed by name and files in episode order, not in the order the downloads finished. A long section no longer stops in the middle of a line, and when it can't all fit, it ends on a line counting what it left out.

## [1.6.2] - 2026-11-27

### Fixed

- A grab on qBittorrent 5.2.0 or later is reported as a grab. Those versions answer an add in a new way. Before, Pearlarr read every such answer as a refusal: the grab failed with "qBittorrent rejected the torrent" though qBittorrent had taken the torrent, no grab notification was sent, and the add didn't count toward `advanced.max_torrents_to_add`, so a run could add more torrents than that cap allows. The next run found the torrent already in qBittorrent and tracked it from there. qBittorrent 5.1 and earlier answer the old way and were never affected.

## [1.6.1] - 2026-11-19

### Fixed

- On a Sonarr that names an order for each series, a run asks Sonarr for a series' order once, when it reads the library. 1.6.0 asked again for every series whose episodes it read, and at every check of a download it was waiting on. A series whose order you change while a run is going can be held for the rest of that run, and the next run reads the new order.

## [1.6.0] - 2026-11-19

### Upgrade notes

- **Take a cache backup before upgrading if you might go back.** The first run after upgrading, a dry run included, moves `cache.db` to schema v9 by dropping the list of grabbed torrent hashes, renaming its `al_id` columns and keys to `anilist_id`, and adding a column for Sonarr's episode count of each title's series, and an older release won't open a v9 file. The Docker image runs once as the container starts (unless `PEARLARR_RUN_ON_START` is off), so take the backup before pulling the new image. With a `pearlarr cache backup` taken first, going back is: reinstall the older release, run `pearlarr cache restore`, and, if this release rewrote `config.yml`, copy `config.yml.bak` back over it, since the older release won't load the rewritten file either. The restored cache knows nothing this release did, so the older release forgets the pending imports this release saved, and with `seadex.use_torrent_hash_to_filter` on it grabs again what this release grabbed.
- **Look through any series Sonarr numbers by another TVDB episode order.** That is a series whose episodes Sonarr numbers by the DVD order or another order TVDB lists, not the aired one. Sonarr's v5 nightlies can do that and v4 can't, so on v4 there is nothing to look through. Earlier versions read such a series' numbers as aired numbers, so the files they imported into it may be on the wrong episodes. The first run after upgrading checks every cached title again and reads the series as aired. When an episode of a title has no file, or none of a release's files is on its own episode, Pearlarr grabs the release again and imports the misplaced files again, downloading the release again if qBittorrent no longer has it. It doesn't notice a release with only some of its files on the wrong episodes, and a copy left on an episode the release has no file for stays until you delete it in Sonarr. So check those series' files in Sonarr yourself. Where a file is on the wrong episode, delete it in Sonarr and the next run checks the title and grabs the release again (with `advanced.detect_arr_activity` on, the default), or import it by hand in Sonarr, matching each file to its episode by content. A pending import saved before the upgrade for such a series is dropped with a warning, unless its files are already imported, and its titles are checked again. That happens at the start of the first run that has the series' aired episodes and scene numbers stored. The first run after upgrading fetches them, so it is the second. Until then nothing is imported from it. See [docs/troubleshooting.md](docs/troubleshooting.md#a-pending-import-that-was-dropped).
- **`imports.pending_max_age_days` is removed.** The next run, or `pearlarr config migrate`, rewrites `config.yml` at the new schema without it and keeps the previous file as `config.yml.bak`. A dry run never rewrites. Hand-written comments stay only in the backup. If your environment sets `PEARLARR_IMPORTS__PENDING_MAX_AGE_DAYS`, unset it before upgrading: the config no longer loads while it is set.
- **`sonarr.ignore_movies_in_radarr` is removed.** The next run, or `pearlarr config migrate`, rewrites `config.yml` without it. If it was off (the default), nothing changes. If it was on, a Sonarr run now checks a movie that is also in Radarr, so its release can be grabbed for Sonarr too, and the `in radarr` rows are gone. To keep Sonarr off such a movie, unmonitor its episode in Sonarr and turn on `sonarr.ignore_unmonitored`. That setting also ignores every other series or title whose episodes are all unmonitored. If your environment sets `PEARLARR_SONARR__IGNORE_MOVIES_IN_RADARR` to anything, unset it before upgrading: the config no longer loads while it is set.
- **`seadex.use_torrent_hash_to_filter` is removed.** The next run, or `pearlarr config migrate`, rewrites `config.yml` without it. If it was off (the default), nothing changes. If it was on, Pearlarr no longer remembers what it grabbed. It compares each release with the files your library has, by release group and file size, as it does with the option off. So a release is grabbed again, even if Pearlarr grabbed it before, when your library doesn't have its files as they were downloaded: they were deleted, re-encoded or remuxed, or replaced by another group's release. To see what it would grab, take the cache backup (the first note), then run `pearlarr run single --dry-run`. To keep Pearlarr off a title, add its AniList ID to `seadex.ignore_anilist_ids`. If your environment sets `PEARLARR_SEADEX__USE_TORRENT_HASH_TO_FILTER` to anything, unset it before upgrading: the config no longer loads while it is set.
- **`pearlarr cache stats` no longer counts torrent hashes.** Its `torrent_hashes` row is gone, and so is the `torrent_hashes` field of its `--json` event, `cache_stats_reported`. `docs/output.md` no longer promises that a JSON field is removed only in a major release: a removal is listed here instead.
- **Eight config keys are renamed, with the same values and behavior.** `imports.wait_timeout` is now `imports.download_timeout`, `imports.ready_timeout` is now `imports.import_timeout`, `imports.digest_interval` is now `imports.progress_line_interval`, `imports.mode` is now `imports.import_mode`, and `advanced.cache_time` is now `mappings.refresh_days`. Under `mappings`, `anime_mappings` is now `anime_ids`, `anidb_mappings` is now `anime_lists`, and `anibridge_mappings` is now `anibridge`. A file with the old names still loads. The next run, or `pearlarr config migrate`, rewrites `config.yml` with the new names and keeps the previous file as `config.yml.bak`.
- **The environment variables for those keys are renamed too.** `PEARLARR_IMPORTS__WAIT_TIMEOUT` is now `PEARLARR_IMPORTS__DOWNLOAD_TIMEOUT`, `PEARLARR_ADVANCED__CACHE_TIME` is now `PEARLARR_MAPPINGS__REFRESH_DAYS`, and so on for each key above. The old names keep working until 1.7.0: a run or `pearlarr config validate` that finds one warns and names the new one. When both names are set, the new one wins. Rename them before 1.7.0.
- **`imports.wait_mode: hybrid` is removed.** It did what `blocking` does, and `blocking` is now the default. The next run, or `pearlarr config migrate`, rewrites `hybrid` in `config.yml` to `blocking`. `PEARLARR_IMPORTS__WAIT_MODE=hybrid` keeps working until 1.7.0, as `blocking`, with the same warning as the old variable names. `--import-wait-mode hybrid` is now a usage error: use `blocking`.
- **`run single --series-id` and `--movie-id` are now `--tvdb-id` and `--tmdb-id`.** They take the same IDs as before: `--tvdb-id` a series' TVDB ID (it implies `--sonarr`), `--tmdb-id` a movie's TMDB ID (it implies `--radarr`). The old flags are now a usage error, so update any script or cron line that passes them.
- **JSON event and field names changed.** A script that reads the JSON event stream (`advanced.log_format: json`) by name needs the new names, and the text log's `key=value` fields use them too. Events: `run_started` → `pearlarr_started`, `cycle_started` → `scheduled_run_started`, `run_summary` → `arr_run_summary`, `run_finished` → `arr_run_finished`, `entry_header` → `title_header`, `entry_detail` → `title_detail`, `ledger_row` → `title_row`, `torrent_graduated` → `wait_row_finished`. Fields: `kind` → `wait_pass` on `wait_started` and `wait_finished` (its values `monitor` → `blocking`, `check` → `deferred`); `pending` → `in_progress` and `deferred` → `left` on `wait_finished`; `cached` → `unchanged`, `added` → `grabbed`, `queued` → `downloading` and `added_records` → `grabbed_records` on `arr_run_summary`; `al_id` → `anilist_id` on `title_header`; `files` → `coverage` on `title_header` and in `needs_action_records` and `grabbed_records`; `kind` → `cause` in `needs_action_records`; `title` → `torrent` and `unmatched_files` → `hand_import_files` on `wait_row_finished`; `added` → `grabbed` and `downloading` → `in_qbittorrent` on `grab_action`; `title` → `name` on `item_started`; `elsewhere` → `another_titles` on `release_skipped`; `queued` → `not_polled` on the text log's "still waiting" line. Values: `title_refuted` → `episode_titles_contradict` (in `cause` and `release_skipped`'s `reason`), `private_only_stale` → `private_only_outdated` (in `cause` and `tip`), `placement_input_missing` → `placement_input_unread` (in `cause`), `input_unread` → `placement_input_unread` (in `release_skipped`'s `reason`), `output.late.entry` → `output.late.title` (in a `diagnostic`'s `origin`), `entry` → `title` in `component` and as the last segment of a title's `path`, and `boot_section` → `boot`, `wait_region` → `wait` and `entry` → `title` in the `kind` of `scope_opened` and `scope_closed`. The `diagnostic` event no longer carries `placed`. Messages follow the console's words, such as "scheduled run started", "arr run complete", "grabbing release" and "would grab release (dry run)".
- **Webhook values and Discord labels changed.** In the generic webhook's `rows`, `outcome` `UNMATCHED` is now `NOTHING_PLACED`, `MISSING` is now `GONE`, and `NOT_CHECKED` is now `QBITTORRENT_UNREACHABLE`. Their `word` "unmatched" is now "unplaced" and "not checked" is now "unreachable", and `ATTEMPT_FAILED`'s "failed" is now "will retry". In Discord, the wait report's "Left pending" section is now "Left for the next run", and in a grab message a release group that was already in qBittorrent is labeled "Already in qBittorrent" instead of "Already downloading".
- **Some console and log words changed.** If you search your logs for them: a title Pearlarr grabbed for says "grabbed" (was "added"), a title with nothing to grab says "up to date" (was "already have the recommended release"), a download still in progress says "downloading" (was "queued"), a wait row not polled yet says "not polled" (was "queued"), and a title SeaDex gave no answer for says "not checked" (was "skipped", and "seadex down" in the summary). A run without qBittorrent credentials is a "dry run" (was "preview mode"), and an arr with no URL or API key is "not run" (was "skipped"). Downloads from earlier runs are "pending imports" (was "carried-over downloads"), and files Pearlarr leaves to you are "left for hand import" (was "held back"). "Manual import failed" is now "Auto import failed". With `imports.wait_mode: deferred`, the wait pass says "Looking at N pending imports from earlier runs" (was "Checking N carried-over downloads"), "wait complete" (was "check complete") and "Wait interrupted" (was "Check interrupted"). In either mode a download left for a later run says "left for the next run" (was "left pending"), and the closing count of downloads still in progress says "N in progress" (was "N pending"). At debug level, the line that lists the files a release leaves out gives each reason in new words: "outside the window" (was "other slice"), "waiting on a parse" (was "held"), "no episode found" (was "skipped") and "episode titles contradict its number" (was "refuted by its run's titles"). Also at debug level, "Sonarr could not parse episode for NAME" is now "Sonarr matched NAME to no series" or "Sonarr matched NAME to a series but to none of its episodes".

### Added

- Sonarr runs read the scene numbers of each series Sonarr numbers by another TVDB order from TheXEM (`thexem.info`), a host Pearlarr didn't contact before, in a new "Fetching TheXEM scene numbers" boot step. Scene numbers are the ones releases give a series' episodes where they number it differently from TVDB, and for such a series Pearlarr takes them from TheXEM instead of Sonarr. Only the series' TVDB ID is sent. The answers are kept in the cache and read again after a week, and `pearlarr cache stats` counts the stored series as `scene_mappings`. While TheXEM is unreachable the stored numbers are used, and a title whose series has none stored yet stays unchecked and is retried next run. A library with no such series has no step and asks TheXEM nothing.

### Changed

- Pearlarr no longer gives up on a pending import after `pending_max_age_days`. A download stays tracked until it imports or leaves qBittorrent. On Sonarr, importing its files by hand ends it too, and a download that needs a hand import says so each run until then. In `blocking` mode a download that never finishes keeps each Sonarr run waiting for `download_timeout`.
- A download that leaves qBittorrent before it imports has its title checked again: the run that notices says so, and the run after it grabs the release again if your library still lacks it. Before, the title stayed cached until SeaDex updated its entry or something else made Pearlarr re-check it. So removing a download no longer stops Pearlarr wanting the release: to stop a title for good, add its AniList ID to `seadex.ignore_anilist_ids`. With `imports.wait_mode: off` Pearlarr doesn't track downloads, so it never sees one leave.
- The first run after upgrading re-checks every cached title once and says so. That way any title an earlier version stopped checking is checked again (see Fixed below).
- When the re-check after an upgrade or a settings change holds grabs past `advanced.max_torrents_to_add`, the next run checks only the titles it held. Before, every run re-checked the whole library and printed the "Matching settings changed" note until one held nothing.
- The `Invalid configuration` error says `unknown key` for a key Pearlarr doesn't have. Before, it said `Extra inputs are not permitted`. When an environment variable set a listed key, its line names the variable: `sonar (set by PEARLARR_SONAR__URL): unknown key`.
- With `imports.import_mode: auto`, an import Pearlarr makes from a download's folder always copies. Before, it copied only when Sonarr's history showed the download as imported, failed, or ignored, and otherwise left the choice to Sonarr, which moves the files out of a seeding torrent it isn't tracking. `move` and `copy` are used as set.
- The post-import category move is skipped when it would take a torrent from a category Sonarr or Radarr doesn't watch into one it does. The arr has no record of that download and would import it a second time its own way. While Pearlarr can't read the arr's download clients (or, for a category nested under a watched one, qBittorrent's subcategory setting) it can't tell, so the move waits for the next run with a warning, unless the torrent has left qBittorrent or is already in that category.
- With `seadex.private_releases: fallback`, the "private-only; a public fallback already covers these files" note is gone. It was how matching by torrent hash said a fallback it had grabbed stood in for a private release. Matching by file size doesn't want the private release when your library has the fallback's files, so the title reads as up to date.
- A release whose files another torrent in the download category already has, such as Sonarr's own grab of it from another tracker, is tracked and imported from that torrent instead of being grabbed again into the same folder. The title's line names that torrent. With `imports.import_mode: move`, that torrent is imported as `auto` instead, so Sonarr chooses as it does for its own grabs. See [docs/troubleshooting.md](docs/troubleshooting.md#a-torrent-pearlarr-never-added) for which torrents count.
- A file numbered as an episode only another TVDB order has, such as half of an episode that order splits in two, is imported onto Sonarr's episode for it when Sonarr lists one, as it can for a series it numbers by another order. That takes the TVDB orders that account for the torrent agreeing on the episode, no other file of the torrent on it or numbered as it, and a file name that carries no episode's title and no bracketed number naming an episode. When Sonarr lists no such episode, the file is left for a hand import. While an episode of the title is empty or has a file that isn't from a trusted group, the download stays tracked and each run names each file left that way with its number in that order, and that episode too when those are the only files left for a hand import. See [docs/troubleshooting.md](docs/troubleshooting.md#files-from-a-dvd-order-torrent-that-sonarr-doesnt-list).
- The console lists the files a download leaves for a hand import under its row, up to five. The log and the notification name them all, as before.
- The Docker image runs Python 3.15. A pip or uv install still needs 3.13 or newer, and 3.15 is now tested.
- A series Sonarr numbers by a TVDB order other than the aired one, such as the DVD order, is read as aired (see Fixed below). Each line that names one of its episodes still prints the number Sonarr shows for it, and the title's block has a `numbers` row that names the order, such as `by Sonarr's DVD order`. An aired episode that order doesn't list prints by its aired number behind the word "aired", as `aired S01E02`.
- An aired episode that Sonarr's order of a series doesn't list is left out, since Sonarr has nowhere to import it. A release with files for such episodes is grabbed for the rest, and the title's block names them in a `left out` row, such as `aired episodes not in Sonarr's order: S01 E02 (1 of 2 files, GROUP)`. A release whose every file is on such episodes isn't grabbed: its line says "skipped" with "(its episodes are not in Sonarr's order of the series)", and the title isn't listed under "needs action".
- A title whose aired episodes are all missing from Sonarr's order of the series gets a "no episodes" row and a warning. It is checked again when the series' order, its episode count, or the title's SeaDex entry changes, and on the next run when SkyHook or AniList was unreachable for it. See [docs/troubleshooting.md](docs/troubleshooting.md#a-title-sonarrs-order-has-no-episode-of).
- A cached title is checked again on the next run when Sonarr numbers its series by another order than it did at the title's last check, or by the same order, other than the aired one, with another episode count.
- A pending import keeps the TVDB episode of each Sonarr episode its files go on. When Sonarr renumbers the series before the import, each file follows its episode to where Sonarr lists it now. A file whose episode Sonarr no longer lists is left out of the import with a warning. See [docs/troubleshooting.md](docs/troubleshooting.md#a-file-left-out-of-an-import).
- On a Sonarr that names an order for each series, Pearlarr tests a series' episodes against the order Sonarr names for it, before it reads the series as aired and before it imports onto its episodes. A series whose episodes aren't numbered by that order is held with a warning: nothing is imported into it until the two agree, and its titles aren't checked unless Sonarr already numbered it by another order when the run started. A series whose order changes during the run is held with a warning until the next run. See [docs/troubleshooting.md](docs/troubleshooting.md#a-series-held-until-sonarr-renumbers-it).
- Sonarr's parse of a file name now keeps the series Sonarr matched the name to, so the first run after upgrading asks Sonarr to parse each cached name once more. A name matched to a series Sonarr numbers by another order is parsed again when that series' order changes.
- The TVDB orders fetched from SkyHook now keep each episode's title, air date, and runtime, which reading a series as aired needs. A series Sonarr numbers by another order is fetched again on the next run when its stored orders lack them. Any series is fetched again within a run when its episodes in Sonarr don't match the order Sonarr names for it.

### Removed

- `sonarr.ignore_movies_in_radarr` (see Upgrade notes). It couldn't be relied on: its check of Radarr's movies never found a title mapped through AniBridge, which with the default mapping sources is nearly every movie, and its check of the titles Radarr had cached was skipped on the re-check after an upgrade or a settings change.
- `seadex.use_torrent_hash_to_filter` (see Upgrade notes). Matching by torrent hash couldn't see what your library has, so a release whose download was lost was never grabbed again. With it goes the list of grabbed torrent hashes Pearlarr kept for each title, which only that option read.

### Fixed

- A finished download in a qBittorrent category Sonarr doesn't watch is imported. Sonarr never sees such a torrent, so Pearlarr reads its download folder and imports the files itself. Before, the download waited and warned "intended files not visible to Sonarr" on every run. This covers a `sonarr.torrent_category` that isn't the category of Sonarr's own download client, and a release that was already in qBittorrent under another category. It needs Sonarr to have a qBittorrent download client, a category set on each one, and a download folder Sonarr can read.
- With a post-import category Sonarr still watches (`tv/done` under `tv` while qBittorrent's subcategories are on, or the category of another of its qBittorrent clients), the leftover queue record is removed as `remove_from_queue` says. Before, Pearlarr expected the move to clear the record and left it. A qBittorrent that doesn't report its subcategory setting counts as having subcategories on.
- A release already in qBittorrent when Pearlarr goes to grab it is tracked from then on, whatever its age and whoever put it there. Pearlarr used to reject one older than `pending_max_age_days` (two weeks by default), so a download Sonarr or you had put in qBittorrent longer ago than that, or one Pearlarr had imported before and still seeds, was left untracked and never imported. On Radarr, Pearlarr reads the last 30 days of import history, so a movie download Radarr imported before that stays tracked until it leaves qBittorrent.
- A title Pearlarr checks and can't finish (a grab that failed, a release that needs a hand import, an error partway through) is checked again on the next run. Before, when an upgrade, a settings change, or a file change in Sonarr or Radarr made Pearlarr check a title it had already cached, the title stayed cached whatever the check found. It wasn't checked from then on until SeaDex updated its entry, so a failed grab was never retried and a warning showed once. Now the title's row or warning shows on every run until a check finishes it.
- A release numbered by another TVDB order of its series, such as a DVD order that counts a special mid-season, is placed by that order. Before, the files whose numbers Sonarr's aired order couldn't explain left the whole release for a hand import. If your library imported such a release by its own numbers, the first run after upgrading notices it and imports the misplaced files again, downloading the release again if qBittorrent no longer has it.
- A release with one file more than its season, because another TVDB order splits an episode in two, imports every file Sonarr has an episode for. Before, none of its files were placed.
- A movie or OVA that the mapping sources put on the wrong special of its series is mapped by its AniList dates when they single out the right specials. That is when the mapped specials aired more than two weeks from those dates, and either exactly as many of the series' specials as the title has episodes aired between them, give or take a day, with a runtime close to AniList's episode length, or the title has two episodes and one such special aired on its first date and one on its last. If your library has such a title on the wrong special, the first run after upgrading imports it onto the right one, downloading the release again if qBittorrent no longer has it, and the copy on the wrong special stays until you delete it in Sonarr.
- A numbered sequence of files is now placed on a title's specials when TVDB doesn't number those specials one after another, such as an OVA whose two episodes are S00E01 and S00E06. For that the specials have to be the title's every episode, each aired after the one before it, so their order is known. Before, such a sequence could be left unplaced when the torrent had other files too.
- A Sonarr title checked while AniList is unreachable is checked again on the next run when Pearlarr has no stored AniList data, air dates included, for a title the check looked up. Before, it was checked without AniList's episode count and format and still cached, until SeaDex updated its entry or something else made Pearlarr re-check it.
- A numbered sequence of files named for another title of the torrent is left for that title, such as a film trilogy's three files in a torrent that also holds a season with three unused specials. Before, the count alone could put the films on those specials, and that kept them off their own titles.
- On a title of one episode, such as a film, a file is placed by the title's name even when Sonarr read a number from it that the series has no episode for, such as `Show Arc - 02` for a film AniList calls "Show Arc Part 2: Subtitle". A file named with the title's name cut short at its number, such as `Show - Tales - Case 2` for "Show: Tales Case.2 - Subtitle", is placed too. Before, both were left unplaced when the torrent held other files.
- On a title of one episode, a file Sonarr matched to no episode is placed by the title's name even when that name is also another episode's title, such as the film "Show: The Flame" in a series whose season has an episode titled "The Flame". Before, the episode's title kept the film unplaced.
- A release numbered by another TVDB order is placed when its torrent also holds a sequence of files named for another title, such as `Show S1 - 01` to `- 13` beside `Show S2 - 01` to `- 07` in a torrent listed under both seasons. Before, the first season's name fit both sequences alike, so neither was placed. The one named for the second season is now left to it.
- A file a download leaves for a hand import is never placed by a later check. It waits until you import it or the download leaves qBittorrent. Before, a later check of its title, or of another title the torrent is listed under, could put it on an episode that isn't its own, such as one half of an episode a DVD order splits in two imported as the whole episode. The cost: the file waits even when a later check could have placed it, such as one whose episode Sonarr has since added. While it waits, the download's other unplaced files are not matched to the open episodes by counting them, a lone one is not taken as the only file left, and a numbered sequence named like the waiting file is not placed by position alone. A file whose own number or title's name points at its episode is still placed.
- A series Sonarr numbers by a TVDB order other than the aired one, such as the DVD order, is read as aired. Each of Sonarr's episodes is matched to the aired episode with the same TVDB episode ID, through the orders Pearlarr stores for the series, so the series' titles are checked, placed, and imported by the episodes they mean. Before, Pearlarr read Sonarr's numbers as aired numbers, and where the two orders differ a title could be checked against the wrong episodes and its files imported onto them (see Upgrade notes). A title whose series can't be read as aired yet, because its aired episodes or its scene numbers aren't stored, is left unchecked with a warning and retried next run. See [docs/troubleshooting.md](docs/troubleshooting.md#a-series-in-another-order-that-was-not-checked).

## [1.5.9] - 2026-11-08

### Changed

- Sonarr's parse of a file name now keeps the series title it read from the name, so the first run after upgrading asks Sonarr to parse each cached name once more.
- The first run after upgrading re-checks every cached title once and says so.

### Fixed

- A file named by number alone that nothing else placed is placed where its numbers fall, when counting them every way the release group could have meant agrees and the listing's titles match AniList's episode counts. A second season's release numbered from one or from the series' first episode imports either way, and a release listed under a title of nothing but specials counts them from one. A number repeated under one title, two ways of counting that disagree, or a series title the run doesn't know still leave the file for a hand import.
- A preview or `--dry-run` no longer reports a "would add" status for a title it would add nothing for. A title whose releases were all skipped or failed to grab prints those lines alone, and one whose release is already in qBittorrent says so, as in a real run.

## [1.5.8] - 2026-11-06

### Changed

- A torrent SeaDex lists under several titles of a show is placed under every one of them, season titles first, then specials titles, and the titles in `ignore_anilist_ids` after the kept ones of each kind. A file another listed title places is that title's: it's never imported for the title being checked, and that title's own grab imports it, unless that title is in `ignore_anilist_ids`, when nothing does. A file only another listed title's mapping could read, and that title left for a hand import, is reported under that title.
- A release none of whose files place on the title being checked, while some place under another title SeaDex lists it with, is no longer grabbed for it. The title is listed under "needs action" with "its files place under another title SeaDex lists it with; any it could not place need a hand import", and the release's "skipped" line counts the files, such as "12 files are another title's, 6 could not be placed". The row stays until one of the title's episodes holds a file of the release at its listed size.
- A pending import no longer places files. It imports the files the grab placed and reports the rest: one the grab left for a hand import keeps the download pending as before, and any other is warned about once a run, or reported unmatched on the first check when nothing else of the download imports. A file the grab left unplaced, such as the leftover of a specials pack whose numbers don't match its listing, or a file in the download SeaDex doesn't list, is no longer imported by its number, as 1.5.7 did. A download still pending from before the upgrade keeps every file its grab didn't place as a hand import, since its record doesn't say which of them were refused.
- A release with a file name Sonarr's parse couldn't read is held until the next run instead of grabbed, unless every file of it is already placed from an earlier grab. The title is listed under "needs action" with "a read the placement needs failed; will retry next run".
- While SeaDex can't be read, a release isn't placed at all, since another title it lists may own some of its files. It's held until the next run, as before.
- A title in `ignore_anilist_ids` is still read when it shares a torrent with another title of the show, so its files are never placed on the other title. It is still never grabbed for. Reading it costs one SeaDex request, since ignored titles aren't in the start-up batch.
- When a show is read, each title SeaDex lists beside the one being checked has its title looked up, once per listed title per run. The lookup is served from the run's caches, and AniList is asked live only for a title the start-up batch didn't fetch.
- The first run after upgrading re-checks every cached title once and says so.

### Fixed

- A batch SeaDex lists under both a show's season and its specials no longer places the season's episodes as specials when the specials title checks it. Before, a specials title checked the batch alone, so a season run it could fit landed on the specials.
- When Pearlarr runs on Windows, a file whose name has a colon as its second character, such as `K: Return of Kings - 01.mkv`, now imports onto the episodes the grab placed it on. Before, Pearlarr read the `K:` as a drive and dropped it from the name, so the import lost the grab's placement and placed the file again from its name alone.
- A file whose name has a letter that case-folds to several, such as `ß` or `İ`, followed by a combining accent now imports onto the episodes the grab placed it on. Before, folding the name twice gave a different key than folding it once, so the grab's record and Sonarr's file disagreed and the import placed the file again from its name alone.

## [1.5.7] - 2026-11-02

### Added

- Sonarr runs fetch the TVDB episode orders (aired, DVD, and the others TVDB lists) of each series they check or a pending import waits on, from Sonarr's metadata service at `skyhook.sonarr.tv`, in a new "Fetching TVDB orders" boot step, and keep them in the cache (cache schema v6). A series is refetched after a week, or a month once it has ended and gone quiet. `pearlarr cache stats` counts the stored series. While SkyHook is unreachable, a title whose series has no stored orders yet stays unchecked and is retried next run.

### Changed

- Pearlarr no longer fetches the tracker page of a release qBittorrent already has. A torrent SeaDex lists under two entries is fetched once instead of twice, and one whose tracker page is down or gone no longer fails the grab.
- A Nyaa grab now makes one small request instead of downloading the release page and the .torrent file. When qBittorrent hasn't named the torrent yet, the grab's name in the console and the log is now the .torrent's own file name instead of the page title.
- A pack whose file titles contradict its numbering, with none of its files placed, is no longer grabbed. The title is listed under "needs action" with "file titles contradict its numbering; import it by hand" until a hand import fills its episodes.
- When only some of such a pack's files are placed, the pack is grabbed and those import. The rest keep the download pending in its grab category: the import line counts them, the log and the Discord wait notification name them, and every run names them again until a hand import fills their episodes or the download reaches `pending_max_age_days`.
- The first run after upgrading re-checks every cached title once and says so.

### Fixed

- A pack numbered by absolute episode, such as `Show.101` or `Show - 0517`, now imports onto the episodes those numbers count to, not where Sonarr reads them as a season and episode (S01E01, S05E17). When its pack can't place a file numbered that way, the file is left for a hand import.
- A release whose file names disagree with their own numbers is left for a hand import instead of imported where Sonarr reads them, and listed under "needs action" until its episodes are filled. That covers a count beside an episode key that names another episode, a key Sonarr worked out from bare digits but didn't match, a number followed by words that name no episode, and a pack numbered past its season's end when the season's absolute numbering counts a special.
- A pack whose names carry another number before the episode's, such as the show's year or a number in its title (`Show 2003 EP 03`, `Show.100.01`), now imports by the episode number instead of being skipped.
- A file named with an episode's title now also matches it when the subtitle is set off by dashes instead of a colon, when the name spells the title's "&" as "and", when the title opens with a number Sonarr took for the episode, or when the title is just the season and episode the name carries (`Show 2 - 05` for an episode titled "2.5").
- When one file of a numbered pack carries the title of the episode another file is numbered for, both are left for a hand import instead of the titled file taking that episode.
- A pack already downloading for one SeaDex entry now also imports for a second entry whose files it numbers right, even when a file it holds for the first is misnumbered there. That file still isn't placed.
- A download with files pearlarr couldn't place, named with no group, now finishes once every episode holds one of its files at a listed size, whether Sonarr imported them or you did by hand, instead of warning every run until `pending_max_age_days`.
- `pearlarr run single` now stops cleanly on SIGTERM and exits 0, like `run scheduled`.
- A SIGTERM during the Sonarr episode fetch stops right away instead of finishing every queued request. One during the import wait notes how many records were left pending, as Ctrl-C does.
- A stopped or killed run keeps every title it finished. Before, it lost all of that arr's decisions and the next run redid them.
- `docker stop` during the container's catch-up run at start no longer hangs until Docker kills it. The run stops cleanly and the container exits without starting the schedule.

## [1.5.6] - 2026-10-25

### Fixed

- Imports no longer stall as "Sonarr busy" while a blocked download sits in Sonarr's queue. Pearlarr asks Sonarr to rescan once per finished torrent instead of on every poll.
- A failed read of Sonarr's command list or episode list during an import poll now waits for the next poll instead of stepping in as if Sonarr were idle.

## [1.5.5] - 2026-10-25

### Fixed

- When a Sonarr restart cuts short the rescan Pearlarr asked for, Pearlarr asks again right away instead of waiting 30 seconds on it and putting the import off to the next poll.
- On Sonarr v5, a download Sonarr had already imported or ignored now imports from its folder instead of waiting until the record ages out.

## [1.5.4] - 2026-10-23

### Fixed

- Pearlarr reaches SeaDex again at its new address, `seadex.moe`. Since SeaDex moved off `releases.moe`, every run had skipped every title.

### Changed

- When a SeaDex request fails, the warning now names the HTTP status SeaDex answered with and, for a redirect, the host it points to.

## [1.5.3] - 2026-09-26

### Fixed

- A title is re-checked on the next run after Sonarr or Radarr imports its Pearlarr grab, so a grab the arr imported only in part no longer stays cached as done.
- A file the same size as a single-file release SeaDex lists for one episode of the series imports onto that episode, whatever its name says, and the grab judges which episodes a release covers the same way. A warning names the file when its name disagrees. When SeaDex or the episode list of one of the series' entries cannot be read, the series' releases are held for the next run instead of grabbed. The first run after upgrading re-checks every cached title once and says so.
- A specials pack numbered in TMDB's specials order is now grabbed and imported onto the TVDB specials SeaDex lists it for, using the AniBridge mappings to pair the two numberings, instead of being skipped for a hand import. A pack still needs a hand import when anything casts doubt on that pairing, for example a number with no pair or a file whose title or size points at another special.
- A file named with an episode range, such as `S01E05-06`, imports onto every episode of the range, not just the first one Sonarr reads, and the grab counts it as covering the whole range. A range reaching past the episodes SeaDex lists the release for is left for a hand import instead of going onto its first episode. When an episode of a multi-episode file already holds a copy of that same file, Sonarr now replaces the copy with the one file instead of keeping both.

## [1.5.2] - 2026-09-25

### Fixed

- A release is grabbed again when Sonarr holds one of its files on more episodes than the release places it on, the shape a batch imported under the wrong numbers leaves behind. The first run after upgrading re-checks every cached title once and says so.
- An import now replaces a file of the release that sits on the wrong episode, so the batch ends up under the numbers the record placed it on. A record already pending when you upgrade is checked the old way until its torrent is grabbed again.
- A specials pack whose episode numbers do not match the specials SeaDex lists it for (an older TVDB numbering) is no longer grabbed, since importing it by those numbers would put files on the wrong episodes. It is skipped and listed under "needs action" for a hand import, every run until every special of the entry holds one of its files or another recommended release's. A pack the run could not judge, its listing or a file name's parse unread, is held for the next run instead of grabbed.

## [1.5.1] - 2026-09-25

### Changed

- A file named with an episode's title imports onto that episode, whatever its number or Sonarr's match said.
- A release whose file titles contradict its numbering is no longer imported by count: its titled files import and the rest are listed as skipped, or as another entry's when the title is another season's episode.
- Openings, endings, previews, menus, commercials, trailers, teasers, and promos are set aside as extras: never imported, and no longer counted among a release's episodes. A file Sonarr matched by its own numbering is never one.
- A sequel's files numbered as its own first season import where Sonarr matched them.
- The first run after upgrading re-checks every cached title once and says so.

### Fixed

- A release Sonarr matched one episode off (a special TVDB counts in the absolute numbering) now imports each titled file onto its own episode instead of the neighboring one.
- Files skipped at grab time no longer import by count once the rest of the release is in.

## [1.5.0] - 2026-09-24

### Changed

- A torrent listed on several AniList entries is tracked by one pending record for all of them. The wait rows and the queued, downloaded, and imported counts now count torrents, not entries, and a multi-entry row's label names every entry. When an entry that already waits on a torrent is re-checked, the torrent's still-unmatched files are matched against that entry's current episode list. Pending records of the same torrent fold into one on the first start after upgrading (cache schema v5).
- Past `advanced.max_torrents_to_add` a run keeps checking the remaining titles without grabbing, so a torrent already downloading stays matched to every entry that lists it. The held titles are grabbed next run and counted in the summary. The title whose grab hit the cap exactly is cached like any other.

### Fixed

- A torrent listed on several AniList entries is verified, removed from the queue, and moved to the post-import category once, after the last entry's files have imported, instead of staying in the grab category when its entries finished in the same pass.

## [1.4.0] - 2026-09-23

### Changed

- The Sonarr parse cache stores each file name's whole parse, so the grab-time map and the import-time placement read one reading per file. The first run after upgrading re-parses every listed file name once.
- Which episodes a release covers is judged at grab time by where the import would place each file, not by the episodes Sonarr's parse matched. A release Sonarr reads into another season, or reads nothing of, is judged where it would import, and a whole-series pack by the entry's own episodes. The first run after upgrading re-checks every cached title once, for Sonarr and Radarr alike, and says so.
- A title whose Sonarr parse request failed at grab time is not cached as done. It is listed under "needs action" with the reason and re-checked next run.

### Fixed

- A release numbered `1..N` for an entry whose TVDB numbering interleaves specials, where Sonarr's matched episodes shift after each special, now imports in the release's own order, at grab time and at import time alike. Both come from one placement pipeline, so the grab-time map can no longer disagree with the import.
- A numbered run of files Sonarr cannot read, such as an OVA run beside a season pack, now imports by its numbering when the run exactly fills the entry's remaining episodes.
- A file that resolves to another entry's episodes at import time is recorded on the pending record and no longer warned about on every poll. A file whose placement waits on a parse Sonarr has not served is warned about from the deadline attempt on. A download none of whose files this record can place is reported unmatched each run instead of waiting out its record.
- A release's own numbering is read from more name shapes: an `S02E01` key, a `- 01 - Title` middle number, a packed `S0101`, and a trailing number after the title. A run numbered from the middle of the series (a split cour's `12..23`) fills a window as wide as it is.
- A whole-franchise pack, where several `1..N` runs fit the entry's window, imports the run the entry's AniList title names, judged by the words that title adds to the series title, and never a run Sonarr already read whole into another season. A one-episode entry with several unnumbered files in the batch (a movie beside its sequel, an OVA beside its preview) imports the file the title names the same way, never a preview or an opening, and never a file that shares only the franchise's name in another language with the title. Pending records now carry the series and AniList titles, so the import reads the same tie-break as the grab.
- A file name with a season token and no episode number (`S2 - OVA`), which Sonarr matches to every episode of that season, now imports as the one-episode entry it belongs to when that season is not the entry's. A file whose Sonarr match resolves outside the entry no longer blocks an unnumbered file from taking the entry's last episode.
- A release numbered `1..N` for a season of N episodes, which Sonarr matched partly onto that season's specials, imports as the season's own numbering. An entry holding an episode TVDB files as a special, such as a recap between two episodes, takes a release run in the series' absolute order. A whole-season release listed on one cour's entry imports that cour's slice and leaves the other cour's files alone. A whole-season release is not sliced for a specials entry or for a season whose numbering has a gap. One Sonarr read, even in part, into another season is neither sliced nor imported file by file as Sonarr read it. A release Sonarr read half into a season and half onto the specials, when the series lists as many specials as the release has files, is not imported as Sonarr read it either: only its own numbering, over an entry as wide as it, places it.
- A release carrying two versions of a file (`- 09` and `- 09v2`, the `v2` trailing or before the title) imports the later version and sets the earlier one aside as a duplicate. Release numbers framed by an `Episode` word or followed by the absolute number in brackets (`S2 - 01 [13] - Title`) are read.
- Where several runs fit an entry, the episode titles the file names carry pick the run whose titles the series list knows, and a run whose titles name only other episodes, or that the entry's AniList title puts elsewhere, is left for a hand import instead of imported wrongly. Season words are compared as counts, so `3`, `III`, `3rd Season`, and `S3` agree.
- Manga volumes and books bundled in a release (`.cbz`, `.cbr`, `.cb7`, `.pdf`, `.epub`) are no longer listed as files to place.

## [1.3.6] - 2026-09-14

### Changed

- An AniList refusal, or a request that exhausts its retries, warns once per arr pass with AniList's reason and stops further AniList lookups for that pass. An id AniList does not know is queried once per arr pass instead of once per field.

### Fixed

- Console rows, Discord embeds, webhook rows, and pending records fall back to the Sonarr or Radarr title when AniList has no answer, instead of `AniList #<id>`. Cached AniList records are served past their refresh age and are no longer deleted while AniList is unreachable, and an entry cached without a name gets one on the next healthy lookup. Stored names that held the id form are cleared (cache schema v4).
- A pending download's row on the console, in the wait summary, and in Discord names the episodes it was grabbed for even when none of its files parsed at grab time, instead of only the title and release group.
- A release whose file names carry no episode number for the entry's episodes, while its other seasons' names do, is grabbed instead of being recorded as already owned, and no longer lets a sibling release duplicate its on-disk copy. The first run after upgrading re-checks every cached title once and says so.

## [1.3.5] - 2026-09-09

### Fixed

- AniList metadata lookups work again. AniList began refusing every request that carries no Referer header (HTTP 403, "temporarily disabled"), which left titles as `AniList #<id>` on the console, in Discord embeds, and on pending records, and drained the AniList cache. Every AniList request now carries the project URL as its Referer.

## [1.3.4] - 2026-09-05

### Fixed

- A download reported as matching no episode now counts as imported once the episodes it was grabbed for hold files from its release group (the import done by hand in Sonarr): its record is dropped and its torrent moves to the post-import category, instead of the same report repeating every run until the record expires.

## [1.3.3] - 2026-09-05

### Fixed

- A download whose files match no episode now ends its wait at once with the reason and the file names, on the console and in the Discord summary ("import by hand in Sonarr"), instead of warning twice and sitting on the readiness deadline. It stays pending and is reported once per run until it expires. The "could not be matched" warning for a partly matched download now waits for a poll whose parses and episode index were all served, so a Sonarr hiccup no longer raises it.

## [1.3.2] - 2026-09-05

### Fixed

- A download whose file-to-episode matches were only worked out at import time no longer sits "not ready" on every later run after Sonarr moves its files out of the download folder: the matches are saved on its record, so later runs verify from the episode files alone. The readiness deadline prints one warning for such a download, and none once it verified.
- A download Sonarr imported before Pearlarr ever saw its files (a `check` wait, or Sonarr's own import beating the first check) takes its matches from Sonarr's history for the download instead of waiting until the record expires.

## [1.3.1] - 2026-09-05

### Fixed

- The wait screen's import bar no longer freezes for minutes while Sonarr copies a season pack: a poll no longer waits out Sonarr's import pass, and the rescan is issued once per poll interval as intended.
- A finished download is no longer left "not ready" while Sonarr is importing it, or is busy importing another download ahead of it. Waiting on Sonarr's import work now pauses the readiness timeout, up to six times its value, an import Pearlarr issues past the deadline is followed to completion, and a record still waiting at the bound is left pending as "unfinished" (its import is running) or "sonarr busy" (another disk command is holding it).
- Two warnings are quiet when they said nothing actionable: a file excluded at grab time (a sibling record's slice of a shared torrent, or a refused duplicate) is no longer reported as unmatched, and an empty folder scan right after completion is debug-only until the readiness deadline.

## [1.3.0] - 2026-09-05

### Upgrade notes

- **The audio preference now outranks SeaDex's best tag.** With `prefer_dual_audio: true`, a dual-audio alternative is chosen over a single-audio release marked best; with it off, a Japanese-audio alternative is chosen the same way. The first run re-checks every cached title once, and a title whose owned copy is now outranked is re-grabbed. Add `Broken` or `Incomplete` to `seadex.ignore_tags` before upgrading to keep alternatives carrying those tags out of the pick.

### Changed

- Release selection applies the audio preference before the best tag. Previously the audio preference only ranked releases within the best set, so an owned dual-audio copy listed on the entry was replaced by a single-audio best.
- A change to the selection rules in code now re-checks cached titles on the next run, the same way a change to the `seadex` settings does.

## [1.2.0] - 2026-08-30

### Upgrade notes

- **Config files are now migrated on disk automatically.** The first run rewrites an old-schema `config.yml` at the current layout, keeping the previous file as `config.yml.bak`. The rewrite regenerates the file from the annotated template with your values filled in: hand-written comments are not carried over and survive only in `config.yml.bak` - until a later schema migration overwrites that backup in turn. A dry run never rewrites.
- **Downgrading needs the backup.** The rewrite stamps the file with a schema version older Pearlarr releases refuse to load; to go back, restore `config.yml.bak` over `config.yml` first.

### Added

- Runs that do not hold the blocking wait (deferred wait mode, and every Radarr run with waiting on) now end with a visible check pass over carried-over downloads. It imports what is ready under the same rules as the blocking wait, and the run summary counts each remaining download by its actual state (queued, downloaded, or imported) instead of assuming queued.

### Changed

- An old-schema config file is now migrated in place at the start of a run, keeping the previous file as `config.yml.bak`, instead of warning on every run. `pearlarr config migrate` remains for migrating without a run.
- An omitted `torrent_category` or `post_import_category` now adopts the matching category of that arr's qBittorrent download client (its grab and imported categories respectively); an explicit value still wins, and an explicit blank (`""`) keeps no category at all.
- The post-import category move now runs before the queue cleanup, and when the effective post-import category takes the torrent out of the arr's watched download category the explicit queue removal is skipped: the leftover entry clears on its own, without Sonarr recording a permanent "download ignored" history row. Setups without an effective post-import category keep the explicit removal under `imports.remove_from_queue`.
- Post-import cleanup now retries transient failures within the run and keeps the download's record on give-up so the next run finishes it, instead of losing the category move or queue removal to a one-shot attempt.

### Fixed

- Overwrite-protection evidence is now kept once per entry instead of copied into each grabbed torrent's record, so torrents of one entry seeded across different runs can no longer disagree at import time about which on-disk files to protect.
- A successful import no longer warns `Could not remove the finished download from Sonarr's queue (status code 500)` when Sonarr never matched the download's title to a series. Dismissing such a queue entry always fails inside Sonarr and records nothing, so Pearlarr now leaves it alone; the entry clears on its own once the imported torrent leaves Sonarr's watched category.
- A Sonarr queue outage during the wait no longer risks a mistimed manual import. A failed queue read now retries on later polls and defers the download at the deadline.
- A torrent re-added to qBittorrent no longer resets its pending-import age on every run, so stale pending records expire on schedule (`imports.pending_max_age_days`).
- A queue entry Sonarr already dismissed no longer draws a removal warning. It now counts quietly as done.
- A deferred post-import cleanup now re-verifies the import before touching the torrent or the queue. If the imported files vanished since the import was verified, the download is re-imported instead of cleaned up; only a torrent gone from qBittorrent is still cleaned up unverified.
- A transient category lookup failure during cleanup can no longer drop a download's record with both the category move and the queue removal silently skipped. Both effects now share one lookup.

## [1.1.0] - 2026-07-29

### Changed

- The wait-and-import subsystem is now on by default: `imports.wait_mode` defaults to `hybrid` instead of `off`. Set `imports.wait_mode: off` to keep it disabled; a config that already sets a mode is unaffected. `pearlarr config migrate` calls out the flip for configs that relied on the old default.
- `imports.post_import_category` is now set per arr, as `sonarr.post_import_category` and `radarr.post_import_category`, next to each arr's grab-time `torrent_category`. `pearlarr config migrate` moves an existing value onto both arrs, keeping the old behavior; until then it is applied in memory at every load.

### Fixed

- Discord grab notifications no longer repeat the series title above the notes when the entry title merely extends it with a season suffix (for example a grab titled `Show Season 2` no longer carries a `Show` byline). A genuinely different series title still shows.

- A release listed with different folder layouts on two trackers (one nesting extras in a folder the other lists flat) is now recognized as one release. Listings are compared by file size rather than by listing path, so fallback mode (`seadex.private_releases: fallback`) no longer re-grabs a batch the library already holds, a cross-seeded copy of a release is no longer grabbed twice, and a listing SeaDex named differently from its twin no longer reports a release the library has as needing action.
- An owned file whose release-group tag a rename scheme stripped now counts as the recommended release when its size matches the listed file exactly (movies: when every untagged file on disk belongs to the listing). Such files previously read as foreign, so a re-check could re-download releases the library already held - including from a different recommended release than the one on disk. Zero or unreadable sizes never match, so a failed zero-byte copy is still repaired.
- A pack import no longer replaces on-disk files that belong to another of the entry's recommended releases, or files a rename left untagged that the grab decision had already identified as that release. The never-overwrite guard only knew the groups Pearlarr itself had grabbed, so a pack import could overwrite a recommended copy that predated Pearlarr. Protection needs size evidence: a release the library holds at an outdated size on any of its episodes is still replaced, and a listing that hides its file sizes neither protects a copy nor condemns one. The opt-in `seadex.use_torrent_hash_to_filter` mode compares no sizes and keeps its grabbed-groups-only guard.
- A same-group size upgrade Sonarr refuses to import (typically over custom-format score) is now imported by Pearlarr over the old files. The old copy carries the same release group as the new one, so the import read it as already done and the run reported imported with the outdated files still in place - and the queue entry removed. Old and new files are now told apart by size against the release's current listing.

## [1.0.9] - 2026-07-28

### Fixed

- Pearlarr again steps in for a download Sonarr refuses to import (for example a recommended release whose custom-format score is below the existing files'). The disk-command deferral added in 1.0.8 was checked right after Pearlarr's own queue rescan - and completing a rescan is exactly what starts Sonarr's next monitored-download pass, so the check deferred on every poll and the download sat blocked until the wait gave up. The rescan now waits for that pass to finish before deciding.
- The import wait no longer abandons a download mid-copy while its own import command is still running, and time spent queued behind another Pearlarr import no longer counts against `imports.ready_timeout`. Imports run one at a time in Sonarr, so with several finishing together the later ones could burn their whole ready window waiting their turn and walk away just as (or even before) their copy ran - reported as `import not ready` when a copy was in fact in flight. The exemption is capped at six ready windows, and waiting on Sonarr's own or a foreign command still counts, so even a wedged command ends in the bounded walk-away rather than an indefinite wait.
- A torrent that carries more than one entry's episodes (a multi-cour pack imported as separate slices) now shows a real files-inserted bar, and each landing file extends the ready deadline as it does for any other pack. Files belonging to the other entry made the whole record count as unmapped, leaving the wait row an indeterminate spinner whose deadline could cut the import off mid-copy.

## [1.0.8] - 2026-07-21

### Fixed

- `imports.ready_timeout` now counts from the last file seen landing instead of the moment the download finished, so a season pack Sonarr imports file-by-file is no longer abandoned mid-copy. Previously the wait could report `0 imported · 1 left` while a healthy import was minutes from done - the episodes then landed anyway, contradicting the notification.
- Pearlarr no longer steps in while Sonarr is executing an import pass or another disk command (a rename or move sweep). Sonarr holds a manual import POSTed meanwhile and replays it verbatim once the blocker finishes, re-copying every file its own pass had placed in between.
- A torrent imported across several passes (some files by Sonarr, the rest by Pearlarr) no longer lingers in Sonarr's queue afterwards, where completed-download handling could one day re-import it. Sonarr clears an entry itself only when a single import covers the grab's full episode count; once every import using the torrent has completed, Pearlarr now removes the leftover queue entry: Sonarr records the download as manually ignored, and the torrent keeps seeding. New `imports.remove_from_queue` (default on) turns this off.

## [1.0.7] - 2026-07-21

### Fixed

- Manual imports now register against Sonarr's download tracking (the command's `downloadId` was sent lowercase; Sonarr keys tracked downloads by the uppercased hash), so Sonarr sees the queue item as handled. Previously its completed-download handling would later re-import the same torrent - deleting the just-imported file and copying an identical one over it.
- A completed download whose Sonarr import attempt failed (queue state `importPending` with a warning - typically the file not yet visible on Sonarr's mount) is now imported by Pearlarr on the next poll instead of waited on for the full `imports.ready_timeout`. Sonarr does not reliably retry such downloads, so the wait only delayed the import by the whole timeout.
- Wait rows, warnings, and completion notifications now name each torrent's own episodes (for example `Show · Group · S02 E06`). Per-episode grabs from one release previously all rendered the identical `Show · Group` label, so a notification could not say which episodes imported and which were left for a later run.

## [1.0.6] - 2026-07-18

### Changed

- `imports.post_import_category` now also applies to Radarr grabs, moving a movie's torrent once Radarr has imported it. Previously the setting was Sonarr-only.

### Fixed

- A torrent that SeaDex lists on both a Sonarr entry and a Radarr movie is no longer moved out of Radarr's qBittorrent category before Radarr imports it. Radarr filters its queue by category, so the early move made the movie vanish from Radarr and never import.
- Torrents that SeaDex lists on several AniList entries (multi-cour batches) now import every entry's episodes; previously one entry's tracking record silently replaced the other's and that slice was never imported.
- `imports.post_import_category` is applied only after ALL entries sharing a torrent have imported, so cleanup scripts keyed on the category can no longer delete data another entry still needs.
- Absolute-numbered batches now import even when the grab-time mapping is missing and the folder holds files outside the entry (a sibling cour, a special, an NC extra). Files place by Sonarr's own series-matched resolution - scoped to the entry and cross-checked against episode ids - instead of an all-or-nothing count a single stray file could veto. Ambiguous names are refused and retried, never guessed.
- The folder-scan fallback no longer warns "will retry" on every poll of a download it is about to handle: the by-id scan fails quietly, the dated history note explains the fallback, and a warning fires only for a genuinely stuck download.
- Warnings and notes emitted while a series is processing now indent with the entry listing instead of breaking it at the left margin.
- Movies whose year parses as an episode number ("Chronicle.2020" read as S20E20) now import to the entry's sole resolved episode when the parsed episode provably does not exist in the series.
- All-numberless specials batches ("Special 1".."Special N") now import in order when the file count exactly matches the entry's remaining episodes; any numbered, seeded, or ambiguous file keeps the whole-batch refusal.
- A bare-season extra ("Show S05 Ending.mkv") that Sonarr matches to a whole season is no longer pre-assigned every episode at grab time - the shape that could import one OP/ED video as twelve episodes. Grab-time assignment now follows import-time's limits and leaves ambiguity for import to refuse.
- Full-season parses are now refused at grab time by Sonarr's own `fullSeason` flag, closing the gap where a season of three or fewer episodes slipped under the span cap.
- Checksum and sidecar files (`.blake3`, `.md5`, `.sha256`, `.mks` subtitle tracks, `.tif`, `.m3u8`) are no longer treated as importable videos, so releases shipping them no longer stick on "intended file missing" warnings.
- A torrent carrying the same filename in two folders no longer warns that the file "could not be matched to an episode" after one copy imported; the warning reports only names that truly went unplaced, once each.

## [1.0.5] - 2026-07-18

### Changed

- Repeated identical Sonarr/Radarr connection warnings now coalesce: the first failure warns as before, repeats drop to the debug log with a running count, a "still failing - attempt N" reminder fires about every `imports.digest_interval` seconds, and a note reports when the call recovers. Import-wait polls (manual-import scans, the download-history probe, the import-time filename parse) also no longer retry inside each call - the poll loop itself is the retry - so a failing poll cycle emits one connection line instead of four and skips several seconds of backoff sleep.

### Fixed

- Re-grabs of a release Sonarr has previously imported (or failed/ignored) now import instead of deferring "for a later run" forever. Sonarr hides such a re-added download from its queue and its manual-import scan returns HTTP 500 on every poll (an unpatched Sonarr bug: the tracked download's import state is never re-initialized), so Pearlarr could neither import nor ever finish - the pending record was eventually dropped silently. Pearlarr now detects the state from Sonarr's download history and imports the files by scanning the download folder directly (translated through Sonarr's remote path mappings), copying rather than moving so the torrent keeps seeding.
- A run during a SeaDex outage no longer advances the Arr-activity checkpoint, so file changes it detected but could not act on (every lookup is skipped during an outage) are re-detected and handled by the next healthy run instead of being silently consumed. Previously such changes were only picked up if some later, unrelated event touched the same series.

## [1.0.4] - 2026-07-14

### Changed

- Releases are now cut end to end by CI: merging the release PR records the README media, tags the version, publishes to PyPI and GHCR, and assembles the GitHub release. `scripts/release.sh` is gone - maintainers run the "Release prepare" workflow instead (see CONTRIBUTING "Releasing").
- The README's media moved to the separate [pearlarr-assets](https://github.com/trevinbrooks/pearlarr-assets) repository, so cloning Pearlarr never downloads a media byte, and each PyPI version's page now keeps its own release's media forever: the package readme pins its images to that repository's immutable `vX.Y.Z` tag at build time, while the GitHub README follows its `main` branch.

## [1.0.3] - 2026-07-13

### Fixed

- The README's screenshot and demo GIF now render on the PyPI project page: they are served from the repository's `assets` branch instead of release-asset downloads, whose forced `application/octet-stream` content type PyPI's image proxy refuses.

## [1.0.2] - 2026-07-13

### Changed

- The README's screenshot and demo GIF are served as GitHub release assets instead of repository files, so the images always show the latest release.

## [1.0.1] - 2026-07-13

### Changed

- `advanced.sleep_time` now defaults to `0` (was `2`), disabling the inter-query rate-limit sleep out of the box and enabling the concurrent episode-fetch fast path by default, so runs are noticeably faster.
  Set a positive value to pace API queries again. Existing configs that already set `sleep_time` explicitly are unaffected.

## [1.0.0] - 2026-07-12

The first release of the fork.

### Upgrade notes

Coming from upstream 0.9.x:

- **The project is renamed** from SeaDexArr to Pearlarr: the package, the `pearlarr` command, the data directory, and the `PEARLARR_*` environment variables all follow (the `seadexarr` PyPI name stays with upstream).
- **The config format changed wholesale**, from flat keys to nested groups with strict validation.
  Rewrite your `config.yml` against the new layout (`pearlarr config init` writes a commented starter, and [docs/configuration.md](docs/configuration.md) documents every key): `sonarr_url` is now `sonarr.url`, `qbit_info` is `qbittorrent.*`, `torrent_tags` is `qbittorrent.tags`, `seadex.public_only` is replaced by `seadex.private_releases`.
  Unknown or misspelled keys now fail at load instead of being ignored.
- **The data location moved** off the install directory to one OS-standard data directory (`~/.local/share/pearlarr` on Linux, `~/Library/Application Support/pearlarr` on macOS).
  `pearlarr config init` writes the new config there. Set `PEARLARR_DATA_DIR` to relocate everything.
  Logs follow the data directory instead of the working directory. `pearlarr paths` prints every resolved location.
- **The cache is not carried over**: the SQLite `cache.db` replaces `cache.json`, and the old file is not read.
  The first run re-evaluates the library from scratch - cheap in the default matching mode, which checks what the arrs already have on disk. See [docs/deployment.md](docs/deployment.md#migrating-from-upstream-seadexarr) before enabling hash matching.
- **Python 3.13 or newer is required** (3.12 support dropped). The Docker image runs 3.14.
- **`SCHEDULE_TIME` is deprecated** in favor of `schedule.interval_hours` (on bare metal a still-set `SCHEDULE_TIME` wins, with a deprecation warning. The Docker image never reads it - set `PEARLARR_CRON`).

### Added

- Wait-for-completion and Sonarr manual import (`imports.wait_mode`: `off`/`deferred`/`blocking`/`hybrid`): Pearlarr waits for qBittorrent to finish grabbed torrents, lets Sonarr import them, and steps in with a series-pinned manual import when Sonarr can't.
  Downloads that outlast a run are carried as pending imports and picked up by a later run.
- `notifications.wait_webhook_url`: a generic outbound webhook (ntfy, gotify, Home Assistant, ...) for the wait-pass summary, alongside the Discord webhook, with `notifications.wait_notify` controlling the push.
- `imports.post_import_category`: move a torrent to a different qBittorrent category (created if missing) once its import is verified complete, e.g. to give finished torrents different seeding rules.
- Arr-side activity detection (`advanced.detect_arr_activity`, on by default): each run polls the arr's history and re-checks titles whose files were imported or deleted arr-side since the last run, so a quality upgrade or manual grab is re-evaluated without waiting for SeaDex to update.
  The first scan covers the last 30 days. A coverage gap re-checks everything once.
- AniBridge mappings as the primary ID/episode mapping source, mopping up titles the other sources miss.
- `seadex.ignore_anilist_ids` (skip specific AniList IDs), `seadex.ignore_tags` (filter releases by SeaDex tag), and `qbittorrent.tags` (tag every added torrent).
- Discord notifications are rich embeds with colors, links, and a version footer.
- The console shows a live cockpit during startup and the import-wait pass (spinners, ticking timers, files-imported progress).
- `advanced.log_format` picks the console surface (`auto`/`rich`/`plain`/`json`). `json` writes one JSON object per event to stdout - a versioned machine interface with a generated event catalog ([docs/output.md](docs/output.md)).
- Rotated logs are dated per-run backups, kept for `advanced.log_retention_days` days, replacing the fixed ten-file cascade.
- New CLI surface:
  - `run single --dry-run` (simulate without grabbing, caching, or notifying), `--movie-id`/`--series-id` (single-title runs by TMDB/TVDB ID), and `--import-wait-mode`/`--log-level` per-run overrides.
  - `config validate` and `config show` (effective config with secrets redacted, safe to paste into a bug report).
  - `cache stats` and `cache check`.
  - `pearlarr --version`, `-h` everywhere. A bare group command prints its help.
  - `replay FILE` (or `-` for stdin) re-renders a captured `log_format: json` / `--json` stream back into the readable text log grammar, for reading a docker-captured log after the fact.
- `--json` on every subcommand (`paths`, `config init`/`validate`/`migrate`/`show`, `cache backup`/`restore`/`remove`/`stats`/`check`) emitting the same `schema_version` 1 envelope as run logs.
- Every config key can be set by environment variable as `PEARLARR_<GROUP>__<KEY>` (for example `PEARLARR_SONARR__URL`). Values are parsed as YAML and an environment override beats the file.
- The scheduled-run cadence is a config field, `schedule.interval_hours` (default 6), re-read each cycle so an edit takes effect without a restart.
- Config schema versioning: `config_version` stamps the file, and a file from an older Pearlarr is migrated automatically in memory at every load (a nested-format file still saying `seadex.public_only` or `private_releases: allow` keeps loading, with a warning naming the fold).
  `pearlarr config migrate` rewrites the file itself at the current schema, keeping the previous file as `config.yml.bak`.

### Changed

- **Private releases are never grabbed** (SeaDex carries no download link for them, and no private-tracker auth is supported).
  `seadex.private_releases` decides what happens when a title's preferred release is private-only: `warn` (default) warns and leaves the title uncached so it is re-checked every run. `fallback` grabs the entry's best public alternative, warning only when none exists.
  Titles satisfied by a fallback are remembered. Switching back to `warn` re-checks them and resurfaces the warning.
- Where multiple preferred release groups cover exactly the same files, only one is downloaded (preferring a public release) instead of all of them.
- `advanced.max_torrents_to_add` defaults to `10` instead of unlimited, so a first run against a large library doesn't flood qBittorrent - later runs pick up where the cap stopped.
  Preview runs ignore the cap and always report the whole library. Set the key to `0` to remove the cap.
- Only configured arrs run: a Sonarr-only (or Radarr-only) config skips the other arr with a ledger note instead of failing every cycle. Explicitly selecting an unconfigured arr fails with a one-line error naming the missing keys. A half-configured arr (URL without API key, or the reverse) is warned about by name.
- `run single` with no selection flags runs every configured arr, mirroring scheduled mode (previously it printed a usage hint and failed).
- Failed CLI commands exit non-zero (previously always 0). A malformed config, missing backup, unreachable arr, or rejected API key is reported as a clean one-line error naming the config keys to check, instead of a traceback.
- `cache backup` writes via a temp file so a failed backup can never destroy the previous good one. `cache restore` copies instead of consuming the backup, so a restore is repeatable.
- `config init` refuses to overwrite an existing `config.yml` unless `--force` is passed.
- The Python import surface is internal as of 1.0.0: the supported interfaces are the CLI, the config schema, the JSON event stream, and the notification payloads.
- Runtime dependencies bumped to current majors (typer 0.26, rich 15, qbittorrent-api 2026.6).

### Deprecated

- `SCHEDULE_TIME` (Docker-era env var): set `schedule.interval_hours` (bare metal) or `PEARLARR_CRON` (Docker, which ignores `SCHEDULE_TIME`) instead. An invalid value now falls back to the configured cadence with a report instead of crashing the scheduler.

### Removed

- `seadex.public_only` (replaced by `seadex.private_releases`, see Upgrade notes).
- Python 3.12 support.

### Fixed

- `advanced.log_level` is honored everywhere: `ERROR` is a real level (the logger previously treated it as `INFO`), and CLI runs no longer force `INFO` regardless of config.
- In `fallback` mode, a public substitute never replaces a copy of the preferred private release you already own: when your private copy is stale-sized, Pearlarr warns and holds the title (the summary names both ways out) instead of overwriting it with the fallback.

## Inherited from upstream

The releases below are [bbtufty/seadexarr](https://github.com/bbtufty/seadexarr) history, reproduced as shipped.

## [0.9.0] - 2025-09-13

- Include PlexAniBridge-Mappings to mop up some missed titles
- Update cache if version/config changes
- Add option to ignore SeaDex update time
- Don't recreate cache on config change
- Add a number of useful CLI commands
- Include option to just check torrents by hash
- Update cache if no suitable releases found
- Check file sizes, for different versions of releases etc.

## [0.8.1] - 2025-09-05

- Fix cache not updating with versions

## [0.8.0] - 2025-09-05

- If we're ignoring Radarr movies in Sonarr, also check the cache
- Do a more proper check for episodes in Sonarr
- Ensure docker-compose run also uses cache
- Fix crash if AniList ID isn't already in cache
- Include AniList name in cache
- Sort cache by AniList ID
- Revert removing trackers

## [0.7.0] - 2025-08-24

- Create a cache to avoid checked entries that haven't updated
- Fix grabbing multiple releases when there's a mismatch in episode parsing
- Removed trackers that aren't used by SeaDex
- Add support for RuTracker

## [0.6.0] - 2025-08-13

- Take Ja-only releases if `prefer_dual_audio` is False
- Catch crash if SeaDex is unreachable
- Cleanup dictionaries
- Search specifically in qBittorrent by torrent hash, to speed up hash checks
- Skip adding downloads to torrent client if download flag not set
- Fix bug where maximum number of torrents added was not respected

## [0.5.0] - 2025-08-08

- Fix UTF-8 encoding warning in log
- Move to episode-based filtering of torrents for Sonarr
- Include SeaDex tags in log and Discord messages
- Add options to ignore unmonitored series/movies
- Save logs to file
- Ensure SCHEDULE_TIME is brought in as a float
- Fix Discord messages not getting pushed if no torrent client selected
- Fix adding too many torrents in one go

## [0.4.1] - 2025-07-31

- Add PyYAML to pyproject.toml
- Added support for AnimeTosho

## [0.4.0] - 2025-07-31

- Added ignore_movies_in_radarr for SeaDexSonarr, which will skip movies flagged as Specials in Sonarr that already exist in Radarr
- More robust config when parameters added
- Build Docker for every main update
- Fix crash when AniDB mapping contains no text
- Use IMDb for finding AniList mappings as well
- Initial support for other trackers
- Better handle Discord notifications and log messages when torrent already in client
- Map potentially weird episodes SeaDexSonarr if in Season 0 (Specials)

## [0.3.0] - 2025-07-30

- Added scheduling in Docker mode

## [0.2.0] - 2025-07-30

- Add Docker support
- Move to config files, to make the call simpler
- Fix crash if torrent in list but not already downloaded

## [0.1.0] - 2025-07-22

- Add support for Radarr

## [0.0.3] - 2025-07-22

- Rename from seadex_sonarr to seadexarr, in preparation for Radarr support
- Add interactive mode, for selecting when multiple "best" options are found
- Add support for adding torrents to qBittorrent

## [0.0.2] - 2025-07-13

- Improved Discord messaging
- Catch the case where we don't find any suitable SeaDex releases
- Include potentially weird offset mappings via AniDB lists
- Add a rest time to not hit AniList rate limiting

## [0.0.1] - 2025-07-12

- Initial release
