# PineaCam Pet Guard

An extensible MaixCAM2 / 松果CAM example combining local YOLO detection, MAP MiniCPM-V identification, configurable zones and audio cues.

## Safety and privacy

Start with photos/videos, Guard OFF and a conservative zone. Verify the actual yellow boundary, dog identification, allowed-pet behavior, entry cue and exit cue before testing around animals. Bounding-box/zone checks are approximate. False identification or sustained detector failure can still cause a false warning or praise.

This public repository contains generic example profiles only. Use the board's private `/root/.local/share/pet_guard/pets.json` for your pet names and descriptions. Never commit `.env`, keys, logs or private pet photos. The API key is read locally and used only in the MAP Authorization header, never in the prompt.

## Requirements

- PineaCam / MaixCAM2 with MaixPy 4.12.6 and its MaixVision runtime.
- Existing `/root/models/yolo11n.mud`.
- Internet access and a personal MAP API key.
- Camera, display and speaker available exclusively to this app.

## Configure the board

Create `/root/.local/share/pet_guard/` with mode 700. Put a private `.env` there:

```dotenv
PET_GUARD_API_KEY=your-personal-map-key
```

On the board, use `umask 077` before creating it and mode 600 for the key file. Do not add `Bearer` or share the key. The app accepts quoted or unquoted values. MaixVision temporary runs may not copy `.env`, so configure it on the board.

From the directory containing the project, upload the template files over SSH,
then customize them privately on the board:

```bash
ssh root@BOARD_IP 'umask 077; mkdir -p /root/.local/share/pet_guard/prompts /root/.local/share/pet_guard/sounds; chmod 700 /root/.local/share/pet_guard'
scp pets.json policy.json root@BOARD_IP:/root/.local/share/pet_guard/
scp prompts/pet_identity.txt root@BOARD_IP:/root/.local/share/pet_guard/prompts/
scp sounds/*.wav root@BOARD_IP:/root/.local/share/pet_guard/sounds/
ssh root@BOARD_IP 'chmod 600 /root/.local/share/pet_guard/.env'
```

Edit `pets.json` for names, species, appearance, `allowed`, and cue filenames. Edit `policy.json` for the zone and timing. Keep one profile per pet. Example cue files are generic speech, and can be replaced with user-recorded WAVs at 24 kHz mono 16-bit PCM, at most 10 seconds. Choose a low volume initially.

## Run

Open `main.py` in MaixVision. The app starts disarmed. Left button tests audio, middle requests a manual full-frame identification, right button arms/disarms guard mode. Yellow is the configured zone. The approach area starts as the full frame so identities can be learned before entry.

For a development update, preserve board-specific configuration before copying. Use SSH/SCP to copy the latest `main.py`, `pets.json`, `policy.json`, `prompts/pet_identity.txt` and `sounds/` to their corresponding locations under `/root/.local/share/pet_guard/`. Keep `.env` private and separate.

## Policy and limits

- YOLO11 runs locally. MiniCPM-V receives one full-frame JPEG per sequential request and returns all visible pet names and approximate centers.
- Two matching identity results are required before the name is used for guard actions. A single cloud result takes around one second on the tested connection, so first entry after a cold start can be slower.
- The box/zone test is approximate. Entry can be configured for one frame and exit for several frames.
- A warned pet receives the exit cue if its box is visibly outside the expanded zone for the configured exit frames, or if it is absent for both the configured duration and processed-frame count. Unknown/ambiguous detections, processing errors and camera stalls reset absence. Sustained detector failure can still cause false praise.
- Warning/praise state is in memory for the guard session only. Stopping guard or restarting the app clears it. There is no guarantee a physical sound was heard.
- The final touchscreen zone-drawing setup flow is planned, not implemented. The current zone is normalized `[left, top, right, bottom]` in `policy.json`.

## Diagnostics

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