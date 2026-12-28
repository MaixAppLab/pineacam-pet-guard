# PineaCam Pet Guard

An extensible MaixCAM2 / 松果CAM example combining local YOLO detection, MAP MiniCPM-V identification, configurable zones and audio cues.

## Safety and privacy

Start with photos/videos, Guard OFF and a conservative zone. Verify the actual yellow boundary, dog identification, allowed-pet behavior, entry cue and exit cue before testing around animals. Bounding-box/zone checks are approximate. False identification or sustained detector failure can still cause a false warning or praise.

Pet profiles are stored in the version-controlled `config/pets.json`. Never commit
`.env`, API keys, logs or private pet photos. The API key is read locally and
used only in the MAP Authorization header, never in the prompt.

## Requirements

### Native tracking (v0.9.0)

The application now requires `maix.tracker.ByteTracker` and `maix.tracker.Object`.
YOLO11 still runs on the NPU. Native ByteTrack replaces the custom frame-to-frame
association code. The Python adapter maps current tracks back to input boxes
for capture-time VLM coordinates and keeps the existing guard state per native ID.

Detector input includes cat/dog candidates down to 0.10 confidence to support
ByteTrack's low-confidence recovery. A new/visible guard observation still
requires 0.45 confidence and unique association. Predicted/lost tracks do not
trigger zone actions. Species labels share an association class because they
can flicker; the VLM remains responsible for individual identity.

The native tracker keeps lost tracks for 30 updates and two position-history
entries. Python identity retention remains limited to one second; a later
recovery must reconfirm identity. Substantial pet overlap invalidates name
evidence while keeping native motion continuity. Camera-motion compensation
and appearance ReID are not added by this integration. A moving camera also
changes the physical meaning of the screen-drawn zone.

The official interface is documented at
https://wiki.sipeed.com/maixpy/api/maix/tracker.html . Availability on the actual
board must be verified. An unavailable API raises an explicit error; there is
no fallback to the old tracker and no automatic firmware update.

Host tests use a deterministic policy test double and separately mock the
documented native API. They verify integration and guard rules, not native
tracking accuracy. On-device acceptance should cover stationary camera/pet,
slow camera approach and retreat, brief missed detection, and two pets crossing.
Compare native IDs, retained confirmations, warnings/praise and local FPS.
Only the updated main.py is needed when running from MaixVision; no new pip
dependencies, model files, credentials or policy migration are introduced.

- PineaCam / MaixCAM2 with MaixPy 4.12.6 and its MaixVision runtime.
- Existing `/root/models/yolo11n.mud`.
- Internet access and a personal MAP API key.
- Camera, display and speaker available exclusively to this app.

## Local development configuration

### Interface language

Set `"language": "zh"` (Simplified Chinese, default) or `"language": "en"`
in the running project's `config/policy.json`. Restart Pet Guard and refresh
the browser. Missing or unsupported language values select Chinese. The camera,
dashboard and web editor share `config/i18n.json`. Its top-level keys are
`zh` and `en`; keep the same message keys and placeholders in both sections.
Missing English strings fall back to Chinese. Copy it with the project;
for temporary MaixVision runs you may instead put it on the board at
`/root/.local/share/pet_guard/dashboard/i18n.json`. Keep the web template and
main.py on the same version. The template is rendered by Pet Guard, not by
opening the HTML directly. Names, user-entered descriptions, coat colors,
filenames, recordings, model prompts and diagnostic logs are not translated.

### Request scheduling (v0.7.1)

The app loads `config/pets.json`. Startup
prints the selected filename. HTTP 429 means the API rejected usage; it is not
a pet-identification result. Consult the MAP account's quota/model limits if
429 persists. Defaults below are app-side starting values, not MAP guarantees:

```json
"min_request_interval_seconds": 3.0,
"max_requests_per_minute": 12
```

These gates cover automatic requests and survive guard toggles and
track replacement during the process lifetime. HTTP 429 waits at least 30 s,
then 60, 120, 240, up to 300 s for consecutive failures; a longer Retry-After
header is respected. The UI displays the cooldown and the HTTP error. Restart
does not remove the service's rate limits even though local counters restart.

One full-frame reply updates all uniquely associated capture-time tracks,
including pets that did not initiate it. Session changes invalidate pending
identity results. Unknown/conflicting spatial associations remain unassigned.
Tracking uses mutual-best geometric matches with separation thresholds; overlaps
and unclear crossings remain conservative. TLS context reuse reduces repeated
setup, but connections still close per request. Local warnings for confirmed
visible tracks continue during API cooldown. Cold-start identity takes at least
two requests and may be delayed further by the rolling budget or service limits.

Set personal dog WAV filenames in `config/pets.json`. If such a WAV is
missing, the loader logs a warning and uses the generic cue. Put recordings
in `sounds/` as 24 kHz mono 16-bit PCM. Named test recordings remain untracked.
A box marked ZONE overlaps the warning boundary; OUT does
not. Overlap includes a pet box surrounding the entire zone. A ZONE box still
needs confirmed identity and entry state before audio is eligible.

Edit `config/pets.json` and `config/policy.json` while developing.
MaixPy resolves them relative to `main.py` in the project's `config/` folder.
Future reference images are reserved under
`pet_images/`. The API key is separate in the ignored local `.env` file:

The `pet_images/` folder holds optional avatars for the settings page. The
VLM flow does not read or upload them. Photo files are ignored by Git.

```dotenv
PET_GUARD_API_KEY=your-personal-map-key
```

Do not add `Bearer` or share the key. The app accepts quoted or unquoted
values. MaixVision temporary runs may not copy `.env` or sibling files; if an
asset is missing, sync the entire project directory to the board for testing.

For manual board testing, sync the project directory over SSH/SCP. This copies
the app assets and configs; the ignored `.env` must be transferred separately
and securely. The project is in active development, so this is not an installer.

```bash
ssh root@BOARD_IP 'umask 077; mkdir -p /tmp/pet_guard/config'
scp main.py guard_stats.py root@BOARD_IP:/tmp/pet_guard/
scp -r web root@BOARD_IP:/tmp/pet_guard/
scp config/pets.json config/policy.json config/i18n.json root@BOARD_IP:/tmp/pet_guard/config/
scp -r prompts root@BOARD_IP:/tmp/pet_guard/
ssh root@BOARD_IP 'mkdir -p /tmp/pet_guard/sounds'
scp sounds/approved_exit.wav sounds/unauthorized_entry.wav root@BOARD_IP:/tmp/pet_guard/sounds/
scp -p .env root@BOARD_IP:/tmp/pet_guard/.env
ssh root@BOARD_IP 'chmod 600 /tmp/pet_guard/.env; cd /tmp/pet_guard && python3 main.py'
```

Edit `config/pets.json` for names, species, appearance, `allowed`, and cue filenames.
Edit `config/policy.json` for the zone and timing. Keep one profile per pet. Example
cue files are generic speech, and can be replaced with user-recorded WAVs at
24 kHz mono 16-bit PCM, at most 10 seconds. Choose a low volume initially.

## Run

### LAN statistics dashboard (v0.12.0)

**Web pet editor (v0.14.0):** choose **Settings** in the header, or open
`/settings` on the same board address. All pet cards are on one responsive page.
The open page checks guard status every second and disables all editing when
guard is active or the device cannot be reached. Stopping guard enables the
form again without discarding drafts. Saves and uploads are also rejected on
the board while armed, independent of browser polling. Set the optional
`avatar` filename explicitly before renaming a pet to retain its existing photo.
Stop guard before editing. Add/edit profiles, confirm removal, then **Save
changes**. Keep at least one pet. Names must be unique and the appearance
description, coat colors, species and size are required. No photo is required:
automatic portraits use the existing name-matched image or a default paw.
Entry and exit sounds default to `unauthorized_entry.wav` and `approved_exit.wav`.
Each media row shows the current file or default. Use **Replace photo** or
**Replace WAV** to upload a replacement. Save changes to return to the dashboard;
failed saves keep your draft in the editor. Use JPEG/PNG (max 2 MiB) and 24 kHz mono
16-bit PCM WAV (max 10 seconds). Uploaded files are kept even if you discard
a draft. Deleting or renaming a profile does not alter historical statistics.

On the first web save, effective profiles (including touchscreen permissions)
are saved to `/root/.local/share/pet_guard/profiles.json`. This becomes the
authoritative profile list for web, touchscreen and guard, surviving MaixVision
redeployments; `config/pets.json` remains the initial seed. Uploads live under
`/root/.local/share/pet_guard/media/`. Policy, zone, histories and API key are
unchanged. The guard reloads profiles while disarmed without a restart. A stale
browser revision is rejected rather than overwriting another editor's changes.
This local editor has no account/PIN: anyone with access to the trusted LAN
can edit profiles while guard is off. Do not expose port 8080 to the internet.

The overview shows all configured pets (including those with zero visits),
photo cards and comparison bars for observed time and warnings. Every guard
period appears newest first, with its times, status and identified-pet totals;
no dropdown or timeline. Unidentified observations remain in the local journal
but are excluded from dashboard pet metrics. Total guard time covers the whole
session. The LAN service exposes only JPG/PNG avatars for configured pets from
the executing project's `pet_images/`, up to 2 MiB per file. Missing or invalid
photos fall back to a paw avatar.
sent to MAP. Restart the app after adding or renaming photos.

Run the app, leave Guard OFF, and open the URL printed after `[pet_guard] LAN page:`
on a phone or laptop connected to the same trusted LAN. The address is in the
startup console, not the pet settings page. Use plain HTTP and port 8080, for example `http://192.168.51.162:8080/`.
Seeing **Guard statistics** verifies access. If the displayed address is a
USB interface or `<board-IP>`, use the camera's Wi-Fi IP from Device Information.
Guest Wi-Fi client isolation, a VPN or a firewall may block peer connections.
If port 8080 is occupied, the console reports the error and guard can still run.
If MaixVision transfers only main.py, first run these commands from the project
directory on your computer. They install only the backend helper and page:

```bash
ssh root@BOARD_IP 'umask 077; mkdir -p /root/.local/share/pet_guard/dashboard/web'
scp guard_stats.py root@BOARD_IP:/root/.local/share/pet_guard/dashboard/
scp config/i18n.json root@BOARD_IP:/root/.local/share/pet_guard/dashboard/
scp web/index.html root@BOARD_IP:/root/.local/share/pet_guard/dashboard/web/
```

For complete projects the helper and web/index.html beside main.py take priority.
Restart after updating. No extra Python packages, database, hosted JS or chart
libraries. The dashboard polls every five seconds and stops serving at app exit.
History remains in `/root/.local/share/pet_guard/statistics/events.jsonl`.
Wall-clock times come from the camera; durations use monotonic time. Each guard
period includes observed zone visits (including allowed/unknown pets), identity
updates, completed warning/praise cues and the stop reason. Track loss ends an
observed visit, not a proven physical exit. Fragmentation can split one visit.
Active sessions show elapsed time; a missing stop after power loss means unknown
end and duration. Unfinished visits may lack a final duration in the journal.
The summary omits unavailable durations rather than counting downtime.

Reset requires confirmation and guard OFF. It deletes only statistics, not WAVs,
permissions, keys, logs or zone settings. There is **no PIN or authentication**:
any client on the trusted LAN can read history and reset it while disarmed. Do
not port-forward. Statistics contain pet names and times, not images or keys.

**Pet settings:** tap **设置** at the right of the header to open
the full-screen pet cards. Opening settings disarms monitoring and discards any
unsaved zone draft. Use 上一只 / 下一只 to browse, then select 允许 or 不允许
from the dropdown. Changes are written immediately to the camera's persistent
`/root/.local/share/pet_guard/permissions.json` (pet name to boolean only).
Both guard and Settings apply these values over the defaults in `config/pets.json`; the guard uses
the new permission when you arm it again. Other profile fields are read-only;
cue filenames are never shown. Profiles without explicit cue filenames use
the two generic cues when changed to not allowed. If saving or validating WAVs
fails, the previous permission stays in effect.

For avatars, put a small square JPEG or PNG in `pet_images/` next to the
running `main.py`, named after the pet (for example `dog-1.jpg`), or set an
optional `"avatar": "custom.png"` in its profile. A missing/unreadable image
uses a drawn paw icon. Avatar files are display-only, Git-ignored and
excluded from app packaging. Sync them separately to the board for testing.
Back (返回) returns to the preview; settings never automatically arms guard.

Run the complete project in MaixVision. The app starts disarmed. The left button
draws/resets the zone and the right arms/disarms guard mode. Manual identification
has been removed. Guard is disabled until a user-defined zone is saved.
The top status strip is 40 pixels high and displays API activity/cooldown.
The drawable view spans y=40 through y=420 on the 640x480 screen.

### Draw a zone

1. Tap 绘制区域. The left button turns apricot and a mint frame/instruction marks
   drawing mode. Guard and identification controls switch to editor controls.
2. Press and drag from one corner to the opposite corner within the camera
   area between the status header and buttons. The mint rectangle follows your
   finger. Either drag direction works. Release to preview it.
3. The green 确认区域 button appears only after a valid rectangle is released.
   Tap it to save, 重新绘制 to clear the draft, or 取消绘制 to keep the previous
   saved zone. Rectangles smaller than 32 pixels on either side are rejected.
4. The left button becomes 重置区域 and guard can now be started. Resetting lets
   you draw again. Stop guard and wait for identification/audio to finish first.

Confirmation atomically updates only `zone` and `zone_defined` in
`config/policy.json`. Keep that file writable on the board. Saved zones survive
restart; bundled `zone_defined: false` requires setup. Failed writes leave the
draft open for retry. The yellow live boundary includes warning_margin, so it
can be slightly larger than your mint drawing. The drawing area excludes UI
bars; reposition the camera if the desired zone is hidden behind them.

The application code and all editable settings/assets currently remain in this
project directory. A future production release will add installation and
first-run setup. Keep `.env` local and private.

## Policy and limits

Version 0.8.1 adds a clear-zone exit path. When at least one animal box is
visible and every detected box is outside the warning zone plus eight pixels
for both 0.25 seconds and exit_frames, pending warned pets receive praise
without another identity request. This helps after a fast movement breaks a
track. An empty view still uses disappearance_seconds/disappearance_frames.
A box inside, processing error or camera gap resets clear-zone evidence.
As with disappearance, missed detection of a pet still inside can cause false
praise. This scene-level inference does not prove which animal moved outside.
The console reports `Exit by clear zone` separately from other exit paths.

Version 0.7.3 uses 1.5 seconds plus at least eight processed frames for
whole-view disappearance praise. This is faster than the previous three-second
default, but sustained detection failures can cause earlier false praise. Existing
board policy values remain effective until edited or synchronized. Visible exits
still use exit_frames and need no API call for a confirmed ongoing track.
An already-playing entry cue completes before an exit cue is played.

`API冷却` means the local request interval or rolling per-minute budget is active;
`API重试` means a server/network-error backoff. Neither blocks local zone or audio
decisions. They can delay re-identification if the original track has been lost.
The device shares the dashboard's forest, mint, apricot and warm paper palette.
Green indicates an available primary action; muted controls include a reason
when setup or processing blocks them. Apricot highlights editing, API waits,
audio playback and permission saves. Stop Guard remains available while working.
Zone confirmation turns green only after a valid draft is released. Settings
shows a round portrait and separate permission and description cards. The
text-only dropdown uses 允许 / 不允许 and highlights the current choice in green.
Navigation is disabled at each end of the pet list.

Version 0.8.0 removes the manual identification feature. Automatic monitoring
continues under the same API budget. A delayed VLM sighting now resets absence
to its image capture time rather than response arrival time, preserving elapsed
absence after that image. Unidentified current detections still prevent a
disappearance decision, so praise cannot be guaranteed immediately after a
track is lost. Audio remains sequential. The previous 1.5-second disappearance
and eight-frame checks remain unchanged.

- YOLO11 runs locally. MiniCPM-V receives one full-frame JPEG per sequential request and returns all visible pet names and approximate centers.
- A tentative name appears with `?`. Normally two matching identity results are required. A solitary uninterrupted track can confirm on one reply at or above `single_pet_confidence` (default 0.90; range 0.80–1.00) if its capture-time center is comfortably inside the only detection, both capture and current YOLO species agree with the profile, and no previous name conflicts. Confidence is model-reported, not a guarantee. Stale/lost/ambiguous replies cannot take this shortcut. A timeout or an unmatched VLM center supplies no new identity evidence.
- The box/zone test is approximate. Entry can be configured for one frame and exit for several frames.
- A warned pet receives the exit cue if its box is visibly outside the expanded zone for the configured exit frames, or if it is absent for both the configured duration and processed-frame count. Unknown/ambiguous detections, processing errors and camera stalls reset absence. Sustained detector failure can still cause false praise.
- Warning/praise state is in memory for the guard session only. Stopping guard or restarting the app clears it. There is no guarantee a physical sound was heard.
- Touchscreen zones are saved as normalized `[left, top, right, bottom]` in
  `config/policy.json`. After a MaixVision temporary run, copy that board file
  back to your local project if you want to preserve it across redeployments.

## Diagnostics

In v0.10.4, weak recovery boxes alone do not erase an existing track's VLM
evidence. Overlapping boxes still block live cues until clear; another strong
box or a weak box supporting a second established track still invalidates
evidence at a crossing. MAP outcomes are written to guard.log as `status=...`;
timeouts include the phase. The connect socket timeout is 4 s, followed by a
remaining-time budget based on 10 s from worker start. This is not a hard
deadline for OS DNS resolution. A slow resolution/connection that consumes
the budget skips the upload instead of submitting a stale image.

Settings edits affect the persistent permissions file **on the board**, not the Mac checkout.
`Permission verified: <name> allowed=True path=...` identifies the exact file
after read-back. Replacing MaixVision's temporary script directory no longer
replaces the permissions. Pet names are the keys: a renamed pet uses its profile
default until edited. Older temporary edits are not migrated; choose the desired
value once after upgrading. `candidate 1/2` is not
a confirmed identity. A same-track allowed pet may retain evidence across an
ordinary boundary crossing; `overlap since capture` is deliberately rejected.
API冷却 is displayed only when pacing is holding back an eligible observation.

Version 0.9.1 checks the status of each native audio write. Console output
distinguishes Audio start, Audio completed/interrupted and cue completion.
A successful write is not proof of audible sound. The selected volume is
reported; check device volume/output and the WAV on hardware if it remains
silent. Pending praise diagnostics every ten seconds report current track
visibility, zone state and absence evidence, without reading credentials.

Version 0.7.2 clips detector boxes to the frame, rejects nonfinite scores and
invalid dimensions, and bounds processing to the 16 strongest pet detections
and 32 retained tracks. This guards inputs to native drawing and bounds noisy
tracking work; it does not establish the cause of any previous device crash.
With more than 16 detections, only the strongest ones are monitored locally.

Every 10 seconds guard.log records FPS, track count, worker state, resident/
peak process memory and available system memory where Linux exposes them.
Python frame errors record the stage, function and line, without exception
text or local variables. Native faults remain best effort in fault.log.
Rapidly crossing/occluded pets can still lose identity and suppress warnings;
the app does not guess identity across an ambiguous crossing.

Timing records separate local YOLO/JPEG work from connection, upload, response wait and audio startup. After a disconnect:

```bash
ssh root@BOARD_IP 'uptime; tail -40 /root/.local/share/pet_guard/guard.log; tail -30 /root/.local/share/pet_guard/fault.log; dmesg | grep -Ei "out of memory|oom-kill|killed process|segfault|ax_pool" | tail -15'
```

Fault logs are best effort. Disable MaixVision image streaming as a comparison if only its connection drops.

## Local tests

```bash
python3 -B -m unittest discover -s tests -v
```

Hardware and MAP behavior still require testing on the board.