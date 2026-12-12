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

### M3 — Low-VRAM Block Streaming & Native MiniMax H3 Port (`internal/latentvideo/h3`)
- Capture minimal golden reference tensors on Colab (L4/H100) from an isolated `/content/comfy_oracle` (strictly outside Go repo).
- Implement double-buffered CPU pinned-RAM <-> GPU async block streaming + quantized Q4/FP8 linear paths + on-the-fly LoRA (`x @ A @ B`) so 20B pruned H3 DiT fits cleanly inside 12-24 GB VRAM.
- Port `H3-Encoder` (Qwen3-VL-32B), `H3-VisualVAE` / `LightVAE` (tiled temporal+spatial decode), `H3-AudioVAE`, `FL2VA`, `Ref2VA`, and 39-frame AV latent-tail continuation.

### M4 — Polish & Clean Upstream Merge into Overgo `master`
- Rebase/sync cleanly with `upstream-local/master`.
- Expose `bookstudio` as a first-class workspace/binary in Overgo and contribute the reusable low-VRAM block-streaming & tiled-VAE primitives to `internal/latentvideo`.
