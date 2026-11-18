# Roadmap

Both follow-up items below were implemented on 2026-11-18. Each section now
records what the code does, the measurements the decisions rest on, what was
deliberately left out, and what is still open — so the remaining work can be
picked up without re-deriving it.

- [1. Task-scoped VRAM residency](#1-task-scoped-vram-residency) — done
- [2. Streaming media responses](#2-streaming-media-responses) — done

---

## 1. Task-scoped VRAM residency

### Implemented

Residency is enforced at the granularity the pipeline already has: one service
process per stage, stopped when the stage ends. What was missing was the
*decision* inside the FlowHMR stage, which started SAM ten seconds early so its
graph loading overlapped the camera solve — a bet that needs room for both
services at once.

- `native_engine/src/vram.{h,cpp}` is now the single source for the card budget
  (`MOCAP_VRAM_BUDGET` overrides `RGB_MOCAP_GPU_MEM_LIMIT` overrides NVML), the
  measured footprint of each service, `flowhmr_plan()`, and the sampled-view
  budget the camera policy uses.
- `flowhmr_plan()` picks, for the run: the SAM graph set (`fused` when it is on
  disk and fits, otherwise the per-iteration graphs) and whether SAM loads beside
  the camera solve or after VGGT has exited. It prints one line saying which and
  why. When even the largest single service does not fit it refuses **before any
  model is loaded** and prints how much is needed and how much there is.
- `flowhmr_project --plan-only` prints that line and exits, which is what the
  check uses to exercise every branch without loading a model. `--layout
  auto|fused|split` on `sam_service` forces a graph set; asking for one that is
  not on disk is an error, not a silent fallback.
- `flowhmr_project` logs `vram: <service> released, N MiB free` after every
  `stop()`, so the sequential plan is observable while it runs.
- The server samples the device's used memory every 400 ms while a stage runs,
  writes `vram: <stage> peak N MiB of T MiB (idle I MiB)` into the job log, and
  reports the same numbers under `vram.stages` in `GET /api/jobs`.

### Measurements

RTX 3070 Laptop, 8 GiB, CUDA provider, 2026-11-18. The figures are the peak the
stage reported minus the idle reading beside it, which is why they are larger
than the weight sizes: the arena holds activations too.

| Service | Resident | How it was isolated |
|---|---:|---|
| `sam_service`, per-iteration graphs | 5.3 GiB | camera locked, so only SAM ran |
| `vggt_service` | 5.7 GiB | 12 sampled views, measured during the full chain |
| `hamer_service` | 3.1 GiB | `hand_refine` stage peak |
| `detector_service` + `reid_service` | 0.9 GiB | `people` stage peak |
| `flow_dit_service` | < 5.3 GiB | never the stage peak; SAM and the denoiser run in sequence |
| `sam_service`, fused loops | 6.3 GiB | not in this store; scaled from the roadmap's split/fused ratio |

Two consequences: SAM (5.3 GiB) and VGGT (5.7 GiB) cannot overlap on an 8 GiB
card, which is the failure this work removes; and the stages that use no model
(`correct`, `flow_export`, `motion_mesh`, `place`, `scene_floor`) report the idle
reading, which is the evidence that the card really is given back between stages.

### Deliberately not done

- **The `acquire(set)` / `release(set)` protocol.** It would let one process
  unload and reload models mid-stage. Nothing in the pipeline needs that once the
  order is chosen correctly, and it would mean a new message type in seven
  services, draining in-flight requests before an unload, and paying the 10 s
  graph load again. Residency at process granularity costs the same peak and no
  protocol.
- **Paging SAM one `decoder_layerN.onnx` at a time.** The per-iteration set is
  5.3 GiB on this store. A card smaller than that would need it; nothing else
  does, and it trades a large run-time cost for a few hundred MiB.

### Still open

- If a card cannot hold 5.3 GiB, the stage now refuses instead of failing
  halfway. Per-layer paging is the next step for that case.
- `hamer_service` shares the crop pipeline with SAM but runs as its own stage, so
  the two never overlap. Keeping that separation is what makes 3.1 GiB enough.
- The footprint table is a measurement, not a model. It decides an order only;
  re-measure it (run the chain, read `vram:*peak`) when the graphs change.

---

## 2. Streaming media responses

### Implemented

`file_response()` no longer reads anything: it resolves the range, opens the file
with `platform::SequentialFile` (`FILE_FLAG_SEQUENTIAL_SCAN` on Windows,
`posix_fadvise(POSIX_FADV_SEQUENTIAL)` elsewhere) and returns a `Response` whose
body is a `Stream`. The connection thread writes the head, then 256 KiB chunks
through one reused buffer, and stops at the first short write — so a client that
walks away stops the reads instead of the server finishing a 2 GB send into a
closed socket.

- The 200/206/416 semantics are unchanged, including suffix ranges and
  `Content-Range`; `check_clip_cpp.py` is the regression gate for them.
- Each file response carries `ETag` (size and write time). A matching
  `If-None-Match` answers 304 with no body, and an `If-Range` that names another
  version makes the client take the whole file (200) instead of a range.
- `HEAD` sends the head and no body, and does no file I/O beyond opening.
- `preview.mp4` is now written as `preview.partial.mp4` and renamed into place
  when the encoder exits 0 (the temporary keeps the `.mp4` suffix because the
  media writer picks its container from the extension); a `GET` while the
  composition or the encode is in flight answers **409** rather than serving a
  half written file.
- `blend.zip` is still built on demand, but it is removed after the response has
  been written (`stream->remove_after`) instead of before.
- JSON, errors and static web assets keep the in-memory body they always had.

### Measurements

`check_stream_cpp.py` serves a 512 MiB export: the process working set grows by
less than 64 MiB (the threshold in the check is 64 MiB; the measured growth is
under a megabyte), the first byte arrives in about a millisecond, and a download
aborted after 64 KiB leaves the server answering `/api/health` immediately.

### Still open

- One thread per connection is still the model. Streaming does not need more, but
  a handful of stalled downloads would pin one thread each; a small worker pool
  with non-blocking sends is the change to make if that ever matters.
- The preview is still written to a file and then served, rather than streamed
  straight from the encoder. The file keeps the existing range and caching
  behaviour, which the page uses when it seeks the preview.
- `Last-Modified` / `If-Modified-Since` are not implemented: C++17 has no
  reliable `file_time_type` → calendar conversion, and the ETag covers the same
  purpose for a local server.
