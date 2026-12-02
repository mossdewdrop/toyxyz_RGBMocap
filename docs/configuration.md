# Configuration

One file decides how an installation behaves: `<install>/.env`. It is read once at
startup, before anything else looks at the environment, and every key in it is
exported as an environment variable — so the pipeline stages and Blender inherit
exactly the same settings and nothing else has to parse it.

`cmake --install` writes the file the first time and never overwrites it afterwards,
because it belongs to whoever runs the server. `packaging/.env.example` in the
source tree is the template it copies and documents every key in place.

## Precedence

```
command line  >  process environment  >  .env  >  built-in default
```

A key already present in the real environment wins over the file. That is how a
service manager (Windows service, NSSM, systemd, a container's `env:`) overrides one
setting without editing the installation, and how a CI job runs two servers at once.

## Keys

| Key | Default | Meaning |
|-----|---------|---------|
| `MOCAP_LISTEN` | `127.0.0.1` | Bind address, and the only thing that decides reachability: `127.0.0.1` = this machine only, `0.0.0.0` = the whole local network, a specific address = that interface only. `localhost` and `*` are accepted as aliases. The API has **no authentication**, so anything other than `127.0.0.1` belongs behind a proxy or a firewall you trust. |
| `MOCAP_PORT` | `0` | `0` = the OS picks a free port (printed on the console and logged). Set a fixed number when a reverse proxy points at it; `8765` in particular is often already taken by other software. |
| `MOCAP_OPEN_BROWSER` | `false` | Open the default browser at startup. The desktop launcher already passes `--open`; this only matters when the exe is started directly. |
| `RGB_MOCAP_BLENDER` | *(empty)* | Blender for the portable `.blend` export: either the executable or the folder holding it. Empty means discover it — `<install>/tools/blender/`, then `PATH`, then the usual install folders. See `docs/blender-export.md`. |
| `MOCAP_FFMPEG` | *(empty)* | ffmpeg: on Windows it converts a clip at import when the OS decoder cannot read its pixel format (10-bit H.264, for instance); on Linux it also encodes the preview video. Empty means `ffmpeg` on `PATH`. |
| `HF_ENDPOINT` | `https://hf-mirror.com` | Where the Model Manager downloads from Hugging Face. |
| `RGB_MOCAP_RESOURCE_SAFETY` | `on` | Stop a job before the card or the Windows commit charge runs out. Only an explicit opt-out turns it off. |
| `RGB_MOCAP_RAM_RESERVE_MIB` | `2048` | System memory kept free for the desktop while a job runs. |
| `MOCAP_VRAM_BUDGET` | *(empty)* | Plan for a card of this many bytes instead of the one NVML reports. The FlowHMR stage decides from it whether SAM and VGGT may be resident together, and the model services cap their arenas with the same number. Also the way to exercise the small-card path on a large card. |

Anything not listed here is not configuration: per-project settings (compute mode,
camera sampling, correction options) live in the project's `project.json` and are
changed from the page, because they are a property of the work, not of the server.

### FlowHMR project options

`project.json` carries a `flow_options` block for the reconstruction itself:

| Key | Default | Meaning |
|-----|---------|---------|
| `camera_interval` | `0` | Frames between the views the shared camera is solved from: `0` picks as many as the card holds, a number pins it. Fewer views are much cheaper and barely move the result — 31 views instead of 101 cost 4 mm of translation on a 1000-frame clip. |
| `sam_hand_stride4` | `true` | Refine the hands on every fourth frame and interpolate the rest, as the reference does. Turning it off costs about twice the feature-extraction time and sharpens the hand-driven detail (a 1000-frame clip moved by up to 55 mm of translation and 79 mm of joints the other way). |

## Recipes

**One machine, one user** — the defaults. The launcher starts the server on
loopback, picks a free port and opens the browser.

**Reachable from the LAN** (trusted network only):

```ini
MOCAP_LISTEN=0.0.0.0
MOCAP_PORT=8080
```

Nothing else has to be enabled: the address is the decision. The start-up log then
names the URLs to hand out, because a wildcard bind has no address of its own:

```
listen=0.0.0.0:8080 (network)
warning: listening on 0.0.0.0 without authentication; keep it on a network you trust, or put a proxy in front of it
reachable at host:8080
```

Then open the port in the OS firewall (and in the cloud security group, if any):

```cmd
netsh advfirewall firewall add rule name="RGB MoCap" dir=in action=allow ^
       protocol=TCP localport=8080
```

On Linux the packet filter is the one to open (`ufw allow 8080/tcp`, or the
equivalent). Nothing else changes: the same `.env` key decides the address.

Binding is only half of it: a server that binds correctly is still unreachable until
the packet filter allows the port, and the first inbound connection on Windows
usually has to be allowed per executable.

**Behind a reverse proxy (recommended for a cloud deployment).** Leave
`MOCAP_LISTEN=127.0.0.1`, set a fixed `MOCAP_PORT`, and let nginx/Caddy/IIS forward
to it. The server stays unauthenticated, so the proxy is where access control,
TLS and rate limiting belong:

```nginx
location / {
    proxy_pass http://127.0.0.1:8080;
    proxy_set_header Host $host;
    proxy_buffering off;        # job logs and long polls stream
    proxy_read_timeout 3600s;   # a reconstruction can run for minutes
}
```

## Verifying an installation

```cmd
curl http://127.0.0.1:8080/api/health
```

The answer names the GPU and the external tools this image can actually use:

```json
{"status": "ok", "gpu": {...},
 "tools": {"blender": {"ready": true, "path": "...\\tools\\blender\\blender.exe"}}}
```

Every start also writes `log/mocap-<timestamp>.log`, whose first lines record which
`.env` was read and where the server listens:

```
env=E:/…/dist/.env
listen=0.0.0.0:8080 (network)
```

`env=` missing means no `.env` was found and the built-in defaults apply. `ready:
false` for Blender means the export dialog will refuse that format — the deployment
has not provided a runtime.
