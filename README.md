# PineaCam Pet Guard · 宠物守门员

Pet Guard watches a zone you draw on a PineaCam (松果CAM / MaixCAM2). For example,
let your cat visit its food bowl while giving each dog a spoken reminder to stay
out. When a warned pet leaves, the camera plays a praise cue. A local dashboard
shows visits, time in the zone, warnings, and praise for each guard period.

**What runs where:** YOLO11 detects cats and dogs on the camera’s NPU. Native
ByteTrack follows them between frames. When identification is needed, the app
sends a **full camera image** and pet descriptions to MiniCPM-V through MAP.
Python matches the reply to the original boxes and decides whether to play audio.
Cloud requests may incur charges. This is a reminder, not a physical barrier.

## Quick start

You’ll need a PineaCam with MaixPy (target: 4.12.6), `maix.tracker.ByteTracker`,
the bundled `/root/models/yolo11n.mud` model, internet access, and a personal
[MAP API key](https://platform.modelbest.cn/). Close other camera or speaker apps first.

1. **Get the project.** Clone the repository or download and extract it from GitHub.

   ```sh
   git clone https://github.com/MaixAppLab/pineacam-pet-guard.git
   cd pineacam-pet-guard
   ```

2. **Configure the key once.** On the camera, create `/root/.local/share/pet_guard/`
   with permissions `700`. In that directory, create `.env` with permissions `600`
   and one line: `PET_GUARD_API_KEY=your-personal-map-key`. Replace the example
   value, omit `Bearer`, and never commit the key. Device QR binding is not a substitute.

3. **Run the project in MaixVision.** Open the project folder, connect the board,
   and run [main.py](main.py). **Transfer the entire [petguard/](petguard/) package**
   along with the launcher and assets. If MaixVision only sends the open script,
   see [Running over SSH](#running-over-ssh). The app starts with Guard off.

4. **Set up your pets.** On a phone or laptop on the same trusted network, open
   the `[pet_guard] LAN page:` URL printed at startup, usually `http://BOARD_IP:8080/`.
   Choose **设置 / Settings**. Replace the example profiles with your pets’ names,
   species, sizes, coat colors, and distinctive markings. Set each pet’s permission
   and select **保存修改 / Save changes**. Photos and custom cues are optional.

5. **Draw the zone and start guarding.** Fix the camera in position. Tap **绘制区域**
   (Draw zone), drag between opposite corners, release, and tap **确认区域** (Confirm zone).
   Check the yellow boundary, then tap **开始看守** (Start guard). Stop guarding before
   redrawing or editing profiles. Opening Settings on the camera also stops guarding.

Start with photos and low volume. Test one allowed pet and one restricted pet,
then move the restricted pet’s image fully outside the zone. Partial box overlap
counts as entry. A missed detection can look like an exit; crossings and slow
cloud responses can delay or suppress a warning.

## Settings and storage

| Setting | Where to change it |
|---|---|
| Interface language | In [config/policy.json](config/policy.json), set `language` to `zh` (default) or `en`. Restart and refresh the browser. |
| Zone and timing | Draw on the touchscreen. Adjust `warning_margin`, volume, confidence, and request limits in the policy file. No `zone` coordinates are needed until you confirm a drawing. |
| Pet profiles | [config/pets.json](config/pets.json) provides initial values. After the first web save, the board’s `profiles.json` takes precedence. The touchscreen can also change permissions. |
| Avatars and audio | Upload JPEG/PNG portraits (up to 2 MiB) or 24 kHz mono 16-bit PCM WAVs (up to 10 seconds). Defaults are a paw portrait and generic “No” / “Good” cues. |
| Statistics | Open the dashboard while the app is running. Reset requires confirmation and Guard off. It does not delete profiles, media, or settings. |

**Preserve your zone when updating.** The drawing is saved in the running project’s
`config/policy.json`, not automatically copied back to your computer. Back it up before
replacing the project. Profiles, permission overrides, uploaded media, and
`statistics/events.jsonl` live separately under `/root/.local/share/pet_guard/`.

**Use a trusted LAN.** The dashboard uses HTTP without a login. Anyone who can
reach it can view history and avatars, and can edit profiles or reset statistics
while Guard is off. Do not forward port 8080 to the internet.

## Code guide

Start with [main.py](main.py) → [runtime.run()](petguard/runtime.py). The launcher
locates the package; the runtime owns the hardware loop and coordinates two
background workers for cloud identification and audio playback.

```text
main.py                  MaixVision / device launcher
app.yaml, icon.png       App metadata and launcher icon
petguard/                Python implementation
config/                  Pet defaults, policy, and UI translations
prompts/                 MiniCPM-V identification instructions
sounds/, pet_images/     Audio cues and optional portraits
web/index.html           Dashboard and pet editor (HTML, CSS, JavaScript)
tests/                   Host-side tests and simulated device scenarios
```

| Inside `petguard/` | What to look for |
|---|---|
| [runtime](petguard/runtime.py), [hardware](petguard/hardware.py), [diagnostics](petguard/diagnostics.py) | Startup, camera ownership, frame loop, shutdown, and health logs |
| [tracking](petguard/tracking.py) | Local YOLO detections and native ByteTrack IDs |
| [vision](petguard/vision.py), [observations](petguard/observations.py) | JPEG encoding, MAP requests, response validation, and matching delayed replies to the original tracks |
| [guard](petguard/guard.py), [zones](petguard/zones.py), [audio](petguard/audio.py) | Identity confirmation, entry and exit rules, zone drawing, and WAV playback |
| [ui](petguard/ui.py), [i18n](petguard/i18n.py) | Touchscreen controls, pet cards, and shared Chinese/English text |
| [server](petguard/server.py), [statistics](petguard/statistics.py) | LAN routes, uploads, JSONL event recording, and dashboard summaries |
| [paths](petguard/paths.py), [config](petguard/config.py), [profiles](petguard/profiles.py) | Resource locations, configuration loading, and persistent profile edits |

## Running over SSH

For a **fresh test copy**, run these commands from the repository root on your
computer. Replace `BOARD_IP` with the camera’s IP. This copies only the runtime
files and generic cues, not your local `.env`, Git history, or personal photos.

```sh
board=root@BOARD_IP
ssh "$board" 'mkdir -p /root/pet_guard/sounds'
scp -r main.py petguard config prompts web "$board":/root/pet_guard/
scp sounds/unauthorized_entry.wav sounds/approved_exit.wav "$board":/root/pet_guard/sounds/
ssh -t "$board" 'cd /root/pet_guard && python3 main.py'
```

For code-only updates, stop the app and copy just `main.py` and `petguard/`.
If MaixVision already transfers the assets but omits Python packages, the launcher
also looks for `/root/.local/share/pet_guard/code/petguard/`. A package beside
`main.py` takes priority. The old standalone `guard_stats.py` is no longer used.

## Development and troubleshooting

Run `python3 -B -m unittest discover -s tests -v` from the repository root.
Host tests simulate MaixPy and MAP; verify tracking, touch, and sound on the board.
For startup or disconnect issues, check `/root/.local/share/pet_guard/guard.log`
and, if available, `fault.log`. `API冷却` means cloud requests are being paced;
local tracking continues.

[PineaCam development guide](https://github.com/TheNight-Watch/pineacam-docs) ·
[MaixPy documentation](https://wiki.sipeed.com/maixpy/) · [Apache-2.0 license](LICENSE)