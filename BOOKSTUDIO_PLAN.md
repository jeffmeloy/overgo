# Overgo BookStudio — Exploratory Side-Quest Plan

Lightweight, pragmatic roadmap for building an automated **Book -> Video** studio in this isolated parallel clone (`/home/ai/Projects/overgo-bookstudio`, branch `book-studio`) with low-VRAM GPU scaling (8-16 GB consumer cards, 24 GB Colab L4, 48 GB 4090 D, 80 GB H100) and clean upstream mergeability into Overgo `master`.

## Design Principles (Why This Dev Loop Is Faster)
- **Zero-conflict isolation:** All BookStudio code lives in `cmd/bookstudio/` and `internal/bookstudio/` (zero edits to `internal/server`, `internal/inference`, `docs/plan.json` until a small engine primitive is ready to upstream).
- **Sub-2s verification loop:** `./scripts/bookstudio_check.sh` runs `go vet`, `go test -race`, and builds `bin/overgo-bookstudio` in ~1-2 seconds with zero GPU required.
- **Zero-build HTML GUI:** Embedded vanilla HTML + ES modules + CSS (`internal/bookstudio/ui/`), matching Overgo's Go-only deployment model.
- **Stage-batched + VRAM-derived execution:** Every stage persists resumable artifacts and unloads before the next stage so `peak_vram = max(stage)` and Colab disconnects lose at most one shot.

## Milestones

### M1 — Working Studio MVP & VRAM Planner (Done)
- Isolated parallel clone on `book-studio` (`upstream-local` -> `/home/ai/Projects/overgo`, `origin` -> GitHub).
- 7-stage resumable orchestrator (`screen_plan -> assets -> audio -> video_render -> video_edit -> composite -> upscale`), single-shot regenerate, lock/approve, take history, SSE live log, and Drive backup.
- Budget-derived VRAM scaling planner (`DeriveVRAMPlan`) covering 8 GB, 12 GB, 16 GB, 24 GB L4, 48 GB 4090 D, and 80 GB H100 (stage isolation, resident DiT block count `K` + double-buffered async prefetch, on-the-fly LoRA overhead, tiled spatial/temporal VAE + LightVAE, max continuation frames/segment).
- Curated MiniMax H3 LoRA catalog (`Pika H3 Flex` 6-step LCM, `natural-face-speech`, `h3-anti-burn`, `camera-motion`, `cinematic-official-v1`, `face-swap`, `character-swap-v15`, `detail-slider`, `focus-slider`) with graph validation and trigger injection.
- Embedded dark-mode HTML Studio UI + Colab L4 bootstrap & notebook (`colab/bookstudio_l4.ipynb`).

### M2 — Live Overgo Stage-Switching, VLM QA, and FFmpeg Mux/Subtitles (Code Done; Colab L4 Live Run Next)
- Wired real `overgo-swap` stage switching (`GET /health?swap=`) strictly once per model family (`LLM -> Image -> VLM -> TTS -> Video -> Edit`), plus `GET /api/overgo/probe` live model discovery & Bearer auth support.
- Wired Overgo's exact `/v1/images/generations` (`response_format="url"` + `/artifacts/content?id=...`), multimodal VLM image QA via `/v1/chat/completions` (`image_url` data URI), `/v1/audio/speech` + `/v1/audio/transcriptions` ASR round-trip, and `/v1/videos/generations` (MP4/GIF).
- Built real FFmpeg timeline compositor (`compositor.go`) that normalizes GIF/MP4 shots to uniform `WxH@FPS`, muxes per-shot WAV dialog tracks, emits synchronized `.srt` subtitles, and upscales approved outputs.
- Verified full live-protocol flow + real FFmpeg MP4/SRT generation in `TestLiveOvergoBackendStageBatchedSwapsAndFFmpeg`.
- **Next:** Run a live 4-shot chapter end-to-end on Colab L4 (24 GB) via `colab/bookstudio_l4.ipynb`.

### M3 — Low-VRAM Primitives, H3 Checkpoint Inspector & Pluggable MiniMax H3 Worker (Core Built; CUDA DiT Kernel Port Next)
- Built `internal/bookstudio/lowvram`: budget-derived `BlockStreamer[B]` (resident prefix + 2-slot double-buffered async prefetch verified to never exceed 4/8/16 GiB budgets under `-race`), zero-copy low-rank LoRA evaluator (`ApplyLowRankAdd`), and seam-blended spatial+temporal `PlanVAETiles` + `FeatherWeight1D`.
- Built `internal/bookstudio/h3`: zero-IO `.safetensors` header inspector (`InspectSafetensors` classifying `h3-encoder`, `h3-fl2va`, `h3-ref2va`, `h3-visual-vae`, `h3-audio-vae`, `h3-lora`, pruned AdaLN, quant layout, and exact block byte size -> wired to `GET /api/h3/inspect`), atomic 39-frame `AVTailState` store with geometry/VAE validation & explicit `last_frame_handoff` fallback, and pluggable ComfyUI MiniMax H3 worker (`ComfyWorker` + `-comfy` flag) for immediate Colab L4/H100 H3+LoRA rendering.
- Upgraded `bookstudio` with multi-chapter manuscript splitting (`SplitBookChapters`), audio-ducked FFmpeg background music mixing, and one-command Colab tarball packaging (`scripts/pack_colab_tarball.sh`).
- **Next:** Run a live Colab L4 chapter (Wan 2.1 native and/or MiniMax H3 worker) and port the H3 DiT/VAE CUDA kernels into `internal/latentvideo/h3` using `lowvram.BlockStreamer` + `ApplyLowRankAdd`.

### M4 — Live Colab L4 Proof, Clean-Room Drama 3 Quantized Audio & Low-VRAM MoE/DiT Scaling (Verified on Live L4)
- Rebuilt all 6 Overgo CUDA PTX kernels for Colab CUDA 13.0 (`overgo-cuda-smoke` verified `[11 22 33 44]`) and verified real pinned-memory CUDA H2D streaming (`11.48 GB/s` on Colab L4, `12.46 GB/s` on RTX 4090 D).
- Verified live GPU *The Monkey's Paw* pipeline on Colab L4 (`Qwen2.5-1.5B-Instruct` live screen plan via `overgo-swap` on `:8085` -> real FFmpeg H.264/AAC `master_cut.mp4` + `.srt` + 2× Lanczos upscale).
- Built clean-room **Drama 3 quantized GGUF** recipe components (`internal/bookstudio/drama3`: zero fish-speech code copied) — verified live on Colab L4 against real 10.2 GB `LattifAI/Drama-3-GGUF` (`drama3-2bpw-k192.gguf` + `mmproj-drama3-q4_k.gguf`), decoding 13-layer Codebook-MTP (686 ms / 4 frames) + ModifiedDAC 44.1 kHz vocoder (7.05 s / 4 frames CPU parallelized) -> playable 44.1 kHz WAV.
- Built VRAM-bounded **LRU MoE Expert Cache** (`internal/bookstudio/lowvram/moe_cache.go`) scaling 35B MoE Drama 3 & 14B–20B DiTs from 8 GB up to 24–80 GB VRAM, plus official `Wan2.1-T2V-1.3B` & Drama 3 `ffn_gate_inp_shexp.weight` `[width, 1]` intake support.

### M5 — Direct each performance from the screenplay (proposed)

Use [Yedp Action Director](https://github.com/yedp123/ComfyUI-Yedp-Action-Director) as a reference for what a director can control. Keep the screenplay editable in BookStudio. A scene should still play correctly when a different renderer, rig or motion library is selected.

#### Start with the five parlour shots

The current project assigns one inferred action to everyone in a shot. Both men walk when Morris enters. Herbert and Mr. White swap seats when the cast list changes order. Every blocking preview stops at 120 frames, even for the 8.4-second warning. Use [the proposed parlour timeline](internal/bookstudio/examples/parlour_direction.json) as a test case. It illustrates new fields alongside existing shot IDs and has no effect on an active project.

| Shot | Performance and sound | What must survive the cut |
| --- | --- | --- |
| 1. Wind | Mr. White looks from the king to the rattling window. Herbert watches him and reaches toward his knight. | Both seats, the moving hand, camera position and eyelines. |
| 2. Mate | Herbert places the knight. Its tap lands on contact. Mr. White reacts without speaking. | The knight stays on its new square. The gate sound leads the reverse angle. |
| 3. Gate | Mrs. White stops knitting, looks at the door and speaks. | The needles stay still. The door and hearth retain their world positions as the camera changes sides. |
| 4. Arrival | Morris crosses the threshold, takes the paw from his coat and raises it. Mr. White stays by the table and follows it with his eyes. | The paw stays in Morris's right hand. The camera, wrist and light carry into the push-in. |
| 5. Warning | Morris speaks while the camera moves closer. Mr. White remains silent. | The hand stays in frame and the final word is audible before the cut. |

#### Who supplies which data

1. **The writer defines the scene.** Extend `Scene` with a reusable set layout, named marks, practical lights, initial cast positions and prop ownership. Keep the existing character, location and prop cards as the identity source. Preserve real scene boundaries across manuscript chunks. Remap nested actor, prop, speaker and target IDs together. Keep props distinct from locations.
2. **The director times the action.** Extend `Shot` with timed cues keyed by stable IDs. Each performer can have independent movement, posture, hand contact, gaze, expression and speech. Reference the authoritative dialogue by ID. Place foley on contact events. Specify framing, focus target, field of view, camera path and easing. Let Qwen propose these choices using named marks. BookStudio resolves coordinates, checks references and keeps manual edits when regenerating a prompt.
3. **BookStudio resolves the timeline.** Use local time in seconds for writing, then resolve cues onto one frame clock after dialogue timing. Store half-open frame ranges and distinguish story duration, generation padding and overlapping guide frames. Fit the H3 frame grid per segment. Split long performances at a safe beat and carry state across segments. Limit preview sampling independently. Never shorten a spoken line to fit a preview or GPU limit.
4. **The renderer binds available assets.** Compile the resolved timeline into the existing `action3d.StageScene`. Add keyed actor and camera tracks, optional rig and motion clip IDs, trim, loop, speed, crossfade, facial track and prop attachment points. Resolve IDs against a local catalog. Missing motion assets should give a named warning and a preview using the scripted poses. Keep file paths, imported camera axes and ComfyUI node IDs outside the screenplay.
5. **Review uses the same cues.** Sample before, at and after significant events. Check identity, screen direction, mouth visibility, contact, prop ownership and speech timing against the script and reference cards. Report the shot, time, actor and discrepancy. Editing a cue invalidates its dependent guides, prompt and takes, plus downstream continuations until their entry state matches again. Keep approved takes available.

#### Implementation order and checks

- **First, make shots 4 and 5 work without a GPU.** Round-trip the example through the planner and editor. Reject unknown references, impossible attachment changes, conflicting actions on one channel and cues outside the shot. At the handoff, assert one owner for the paw, a stationary Mr. White and continuous camera, wrist and gaze. Reordering the cast must leave the result unchanged. Older projects without cues keep their existing blocking.
- **Then cover shots 1 through 5.** Carry the entire physical state through a continuation. On a camera cut retain the set and actor state while allowing new framing. Treat sound bridges separately. Verify the knight move, the gate sound and the two continuous joins. Only trim frames that were actually used as overlap.
- **Then preview and render.** Let the editor scrub named beats and inspect the start, contacts and final pose before generation. Bake timed pose, depth and shaded passes first. Add alpha, normals, edges and textured passes only for consumers that use them. Show which passes each backend consumed. Keep Ref2VA's photographic references separate from diagnostic renders and use supported H3 image and audio guides for continuity. A saved preview alone does not demonstrate control over the generated clip.
- **Finally, verify the export.** Compare a short rendered pair with its timing sheet and check the final frame, audio and subtitles after overlap removal. Test an optional Yedp export separately with a real rig, camera and baked pass before claiming compatibility. No dependency on its browser editor is required for ordinary BookStudio projects.

### M6 — Surgical In-Place Latent Range Edits, Keyframe-First Repair, Script Edit & NLE Take Comping (Built & Verified)
Inspired clean-room by multi-shot continuity studios (`H3 Continuity Studio v2.2`, `Filmworkbench`, `H3 LongForge v8`):
- **Screenplay continuity & pacing audit + Script Edit inside Movie Edit:** `ValidateScreenplayContinuity` + `AutoRepairScriptContinuity` + `EditShotScript` detect and repair vanishing cast (carrying established characters into `background_character_ids`), 180° axis flips, speaker/cast mismatches, and rushed WPM pacing while keeping previous takes intact.
- **Persist AV latents & `[In, Out]` H3 grid range repair:** `SaveLatent` node persistence + `BuildRangeEditWorkflowGraph` (`SnapRangeToH3Grid` on `17*k+5`) locks prefix (`frame_idx=0`), suffix (`frame_idx=-1`), and optional `LoadLatent` partial denoise, then splices via `SpliceRangeWithFFmpeg`.
- **Keyframe-first "Fix Frame" loop:** `Runner.FixShotFrame` extracts the exact frame at `time_sec`, generates a fast `MiniMax-H3-Image` repair, verifies it via controlling VLM (`Swift-Qwen4-35B-A3B`), and pins it at `frame_idx=fixOffset` during range repair.
- **Non-destructive NLE timeline & take comping in HTML GUI:** `GET /continuity`, `POST /script-auto-repair`, `POST /script-edit`, `POST /fix-frame`, `POST /repair-range`, and `POST /select-take` wired directly into `internal/bookstudio/ui/app.js`.

### M7 — Clean Upstream Merge into Overgo `master`
- Rebase/sync cleanly with `upstream-local/master`.
- Contribute reusable low-VRAM block-streaming, LRU MoE caching, tiled-VAE, and Drama 3 Codebook-MTP / ModifiedDAC CUDA primitives to Overgo `master`.
