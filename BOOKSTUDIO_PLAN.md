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

### M4 — Polish & Clean Upstream Merge into Overgo `master`
- Rebase/sync cleanly with `upstream-local/master`.
- Expose `bookstudio` as a first-class workspace/binary in Overgo and contribute the reusable low-VRAM block-streaming & tiled-VAE primitives to `internal/latentvideo`.
