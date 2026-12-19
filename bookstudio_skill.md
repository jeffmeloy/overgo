---
name: bookstudio-h3-production
description: Simplified, empirically verified BookStudio production skill for Colab L4 (24 GB) — leaning strictly into what beat our A/B benchmarks across v3, v4, and v5: PRISM_DMAD_PDMD_int8 (8 steps) + 2-Pass 3D-Conv Latent Upscale (4 steps, 960x544 -> 1344x768) + 20% SLA + 50% Pinned Last-Half Overlap + Native H3 Audio + Clean Single-Subject Krea/Kontext Cards + Surgical Single-Clip Re-Renders.
---

# BookStudio Production Skill (MiniMax H3 on Colab L4)

Lean, empirically verified production reference for BookStudio on an NVIDIA L4 (24 GB VRAM / 53 GB RAM). Every rule below is backed by direct A/B comparisons across full 3-Act productions (`v3` [final_output](final_output/monkeys_paw_full_v3_krea_cinema_1344x768.mp4), `v4` single-pass/Drama-3, and `v5` 2-pass+MotionContext). **Simplify by cutting what hurt quality or speed; lean into what consistently works.**

---

## 1. Empirical A/B Verdict & Simplified Target Stack

| Dimension | `v3` Baseline (**Winner Overall**) | `v4` (`int8_convrot` + Drama-3) | `v5` (`PRISM` + 2-Pass + MotionContext) | **Simplified Production Stack** |
| :--- | :--- | :--- | :--- | :--- |
| **Checkpoint & Guider** | `PRISM_DMAD_PDMD_int8` (`8` steps `euler`/`beta`, shift `12/3`, `BasicGuider`) | Un-distilled `int8_convrot` @ `CFG=1`, `20` steps (soft & 2.5× slower) | `PRISM_DMAD_PDMD_int8` (`8` steps) | **`PRISM_DMAD_PDMD_int8.safetensors`** (`8` steps `euler`/`beta`, shift `12/3`, `BasicGuider`, `UseSpeedLoRA: false`) |
| **Pass-2 Upscale & SLA** | **`960×544 → 1344×768`**, **`4` steps**, SLA `20%` (`0.2→1.0`) — **~5.5–6h** | Single-pass `1152×640` — **9.1h** (soft, `2.35 Mbps`) | `960×544 → 1344×768`, **`6` steps**, SLA `35%` (`0.2→0.9`) — **7.2h** | **`960×544 → 1344×768`, `4` steps (`denoise=0.45`), SLA `20%` (`0.2→1.0`)** — fast & crisp (`~5.5–6 Mbps`) |
| **Continuation Join** | **50% (`175f`)** MP4 overlap (38m/clip, voice bleed) | Zero-VAE `22f` single-pass (soft) | Zero-VAE `22f` + unmasked Pass 2 (seam shifts) | **5-frame (`0.21s`) closed-lip tail anchor (`parentTailFramesRel`, zero carried audio) within scenes (`~12m/clip`, pixel-exact); `t2v` + `0.55s` `xfade` dissolve strictly between scenes** |
| **Voice & Audio** | `minimax-h3-native` + cello drone under speech | External `Drama-3` `<Audio K>` (flat American tilt) | `minimax-h3-native` + **`non_diegetic_music: N/A`** (crispest British speech) | **`minimax-h3-native` (zero `<Audio K>`) + `non_diegetic_music: N/A` on dialogue** + `48 kHz` EBU R128 loudnorm |
| **Character Card Citations** | `<Subject N> is Name from <Picture N>` (clean cast) | 2-panel spatial phrasing + fedora prop glitch | 2-panel spatial phrasing → **2× Mr. White & ghost window faces** | **Simple `<Subject N> is Name from <Picture N>`** — *never* write spatial panel layouts in prompts |
| **QA & Polish** | VLM review + targeted re-render of flagged clips | None | None | **Shot-1 gate + full-film contact-sheet audit + surgical single-clip re-render only on defects** |

### What We Removed (Proven Regressions)
1. **Never combine Zero-VAE `MiniMaxH3MotionContext` with 2-Pass Latent Upscale:** `MiniMaxH3LatentUpscaleWithModel` strips `MotionContext`'s `noise_mask`, and `UseMotionContext` skips Pass-2 `MiniMaxH3AddGuide` (`node 83`) — causing unmasked Pass-2 seam shifts, broken geometry (missing door bottoms), short-carry hard cuts, and `geiru_drop` tail-word clipping. BookStudio enforces `useMotionCtx := UseMotionContext && !LatentUpscale`.
2. **Never write 2-panel spatial layout text in `subject_definitions`:** Saying *"from the close-up portrait on the left and full-body standing pose on the right of `<Picture N>`"* causes `PRISM_DMAD_PDMD_int8` to render literal duplicate copies of the character and floating ghost faces in background windows. Always write `<Subject N> is Name from <Picture N>`.
3. **Never inflate Pass-2 refine to `6` steps or SLA to `35% / end_percent=0.9`:** Adds ~30% wall-clock time (~1.5h+ on L4) and increases Pass-2 hallucination drift without beating `4` steps @ `20%` SLA (`0.2→1.0`).
4. **Never run un-distilled `int8_convrot` under `BasicGuider` (`CFG=1`):** 2.5× slower and noticeably softer than CFG-distilled `PRISM_DMAD_PDMD_int8`.
5. **Never bind dry external TTS (`<Audio K>`) by default:** Suppresses H3's native British theatrical acting and room reverberation.

---

## 2. Asset Policy (Clean Visual Anchors)

- **Characters (`char-N_card.png`):** One single-character `FLUX.1-Krea` portrait + `FLUX.1-Kontext` full-body 2-panel sheet per character.
  - Give each character a **distinct silhouette and color palette** (e.g., brown herringbone tweed/burgundy waistcoat, charcoal waistcoat/black tie, forest-green wool dress/lace collar, olive military greatcoat, black frock coat).
  - **No worn hats or temporary story props** on indoor character cards (holding a hat at one's side is safe; wearing one spawns duplicate hats).
  - Cite simply as `<Subject N> is Name from <Picture N>` (never mention left/right panels).
- **Locations (`loc-N.png`):** One **single-room empty establishing plate** per location (zero 2×2 grids, zero people). Bake high-contrast warm/cool cinematic lighting directly into the plate (e.g., warm amber hearth firelight vs. cold indigo rain-streaked window).
- **Props (`prop-N.png`):** One isolated single-object studio still per hero prop (zero hands).
- **Strict Per-Clip Scoping & Scene-Locked `<Subject 1..N>` (`<= 9` `<Picture N>`):** Bind only active cast + active room plate + in-shot props, always ordered in the scene's locked canonical cast sequence (`sceneCanonicalCharacterIDs`) so `<Subject 1..N>` / `<Picture 1..N>` never reshuffle mid-scene when speakers take turns.
- **Departed-Actor Seam Break:** Keep an exiting character bound in `character_ids` through the clip in which they finish exiting the doorway, then start the *next* clip as a fresh `mode="t2v"` (`transition_in="match_cut"`) shot rather than `continue` — dragging a departed actor across a 50% pinned overlap forces H3 to morph them into another cast member.

---

## 3. Audio Strategy (`minimax-h3-native` Default)

- **Always default to `tts_model: "minimax-h3-native"` (zero `<Audio K>` WAVs):**
  - Describe age, accent, vocal timbre, and emotional delivery **outside `<d>`** in `detailed_description`.
  - Keep **`non_diegetic_music: N/A` on every dialogue shot** so 100% of H3's 32 kHz AudioVAE stays crisp on speech and diegetic foley (use score only on pure silent/montage shots).
  - Enable **`normalize_audio: true`** during `-composite-cinema` to resample 32 kHz H3 tracks cleanly to `48 kHz` stereo AAC (`>= 224 kbps`, EBU R128 loudnorm).
- **Opt-in `<Audio K>` only** when cloning a specific real person's voice (matching accent & acoustic space; silent shots never bind `<Audio K>`).

---

## 4. Screenplay Authoring, LLM Direction & H3 Grammar

- **Structured Screenplay + `Swift-Qwen4` LLM Direction:**
  - Author shots with explicit cast, blocking/positions, verbatim dialogue, exits, and soundscape, then let `Swift-Qwen4` write rich physical cinematography prose (micro-acting, lighting key/rim, natural camera moves) — avoid mechanical fallback templates.
  - Keep clips `7.5–15s` (snapped to `17k + 5` frames, max `362f` / `15.08s` on 24 GB / 53 GB L4).
  - Never write literary narrator prose (*"he makes a fatal mistake"*) — describe only observable body motion, facial expression, and verbatim `<d>` speech.
- **No Intra-Scene `t2v` Cuts — 5-Frame Closed-Lip `continue` Within Scenes, `t2v` + `dissolve` Strictly Between Scenes:**
  - **Within a continuous scene:** Always keep every shot after `sh01` as **`mode="continue"`** anchored on the **5-frame (`0.21s`) closed-lip tail** (`parentTailFramesRel[len-5:]`, zero carried prior-speaker audio, `continuation_overlap_ratio: 0`). Empirical v7 A/B proved this locks pixel-exact room/furniture/wardrobe continuity, eliminates voice hijacking & garbled overlap speech, preserves full camera mobility (smooth pull-backs & pans to fireplace/doors), gives the full `~14s` story budget per clip, and runs **3× faster** (`~12–18m` vs `38–40m`). Even after an actor exits, they are already gone behind the closed door in the last 5 frames.
  - **Between scenes or when narrative time passes** (location change or hours elapsing in the same room, e.g. Herbert leaving for work at breakfast → Maw & Meggins emissary arriving later that afternoon): Start a fresh **`mode="t2v"`** shot with `transition_in: "dissolve"` (`0.55s` `xfade=fade`) for scene changes or **`transition_in: "fade"` (`1.20s` `xfade=fadeblack` fade-out/fade-in through black)** for explicit passage of time (or Act Title Card at act boundaries). Never hard-cut or `continue` across time-skips.
  - **Single-Prop & Opening-Frame Lock Rules:**
    - Bind hero props with `"The single <label> appearing in this shot is <Subject K>."` — never `"<Subject K> rests clearly in frame."` (which spawns a duplicate prop on a table when an actor is also holding it).
    - When a shot opens mid-action around a critical state (e.g. a bolted door under attack), state `"From the very first frame, the heavy oak door is completely closed, bolted, and chained shut"` explicitly so H3 never starts with the door ajar.
  - Anchor every room detail strictly to the generated empty location plate (`Room Plate Geometry` in `screenplay.md`) and review `screenplay.md` before GPU spend (`0` errors / `0` warnings).
- **Canonical 6-Section R2V Grammar (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`):**
  - Sequential `(S1)`, `(S2)` speaker IDs in playback order; action/emotion/accent **outside** `<d>`; inside `<d>` only `[English]` + verbatim words (no `...`, single terminal `.`/`?`/`!`, no punctuation after `</d>`, explicit mouth-closing cue between turns).
  - Embed H3 camera vocabulary naturally (`Push In`, `Pull Out`, `Pan Left/Right`, `Track`, `Static Shot`, `Arc Shot` + `with small amplitude at slow speed`).
- **CFG=1 Clean-Frame Hygiene:**
  - Positive wording only (never `"no modern items"` or `"without hands"`).
  - Avoid unsolicited analog FX poison words (`35mm`, `film grain`, `vignette`, `crackle`, `flicker`, `lens flare`, `VHS`) — write `"warm steady amber firelight"` and `"low hearth embers"` instead (and never regex-double words like `"warm warm"`).

---

## 5. Fast, Reliable 2-Pass Rendering & Continuity (Colab L4)

- **Default 2-Pass Cinema Recipe (`~5–5.5h` for 19 clips / `~14` compute units on L4):**
  - **Pass 1 (`960×544`):** `PRISM_DMAD_PDMD_int8.safetensors`, `8` steps (`euler` / `beta`, shift `12.0 / 3.0`, `BasicGuider`), `ModelAttentionBackend("comfy kitchen attention")` + `BlockSparseAttention` (`sla`, `keep_percent: 20.0`, `start_percent: 0.2`, `end_percent: 1.0`, `sink_conditioning: "exact_kv_and_rows"`).
  - **Continuation (`mode="continue"`):** **5-frame (`0.21s`) closed-lip tail anchor (`continuation_overlap_ratio: 0`)** via `parentTailFramesRel` pinned in **BOTH Pass 1 (`node 52`) AND Pass 2 (`node 83`)** (zero carried prior-speaker audio), then cleanly 5-frame trimmed in `-composite-cinema`. Scene changes (`mode="t2v"`, `transition_in="dissolve"`) stitch with a real `0.55s` `xfade` + `acrossfade`.
  - **Pass 2 (`1344×768`):** `MiniMaxH3LatentUpscaleWithModel` (`minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`) + **`4` refine steps** (`denoise: 0.45`), separating Pass-2 video (`node 62`) with untouched Pass-1 32 kHz stereo audio (`node 63`), saved at CRF 17 H.264.
  - **Single-Pass Opt-In Only:** Zero-VAE `ComfyUI-H3-Motion-Context` (`UseMotionContext: true`) is strictly for single-pass (`LatentUpscale: false`) workflows.

---

## 6. Colab L4 Operations, QA Loop & Archive Layout

- **Keep the L4 Runtime Alive (Use the Standard Batch Runner):** Always drive multi-hour Colab renders via `python3 /content/overgo/colab/run_project_l4.py --data ... --project ...` (resumable, foreground pure-Python with 60s live ComfyUI step heartbeats, detached BookStudio server, `--shot-1-gate`, `--shots` surgical re-renders, automatic `tmpfiles.org` uploads). Never background `nohup` (90-min idle VM recycle) and never `%%bash`.
- **ComfyUI Launch Flags & Warm Inter-Clip GC:** `--lowvram --cache-none --max-upload-size 512 --disable-auto-launch` (`--cache-none` frees intermediate node RAM immediately and prevents host-RAM OOMs during `362f` `1344×768` VAEDecode on 52 GiB swapless L4 VMs); between successful clips BookStudio runs soft `FreeCacheOnly` (`unload_models: false`) to avoid cold-reloading 35 GB of model weights from disk, falling back to full `FreeMemory` on error. Optionally set `refine_steps: 3, refine_denoise: 0.40` for ~25% faster Pass 2.
- **Built-In Full-Clip & Seam Audit (`-audit-project`):** Run `go run ./cmd/bookstudio -data <dir> -audit-project <id> -audit-dir <out>` to generate per-clip 6-frame full-span grids, full audio WAVs, `volumedetect` silence checks, `ffprobe` A/V parity, and side-by-side seam-pair sheets (`seam_pairs_*.png`) in one command — inspect EVERY clip end-to-end and fix root-cause code/prompts before downstream clips run.
- **Incremental Pulls (`<= 35 min`):** Upload each clip immediately and pull locally before `tmpfiles.org`'s 60-minute expiry. For final movies `> 100 MB`, split into 60 MB chunks (`split -b 60M`) and verify `sha256sum` after reassembly.
- **Targeted Per-Clip Review & Polish Loop (Catch & Cure Root Causes Early):**
  1. **Full-Clip Visual + Full-Audio Review on EVERY Clip:** As each clip finishes and pulls locally, extract a **6-frame full-span contact sheet** (`5%..95%`) AND the **entire `00:00..end` audio WAV**, then inspect **both** end-to-end (voice identity/gender on every line, verbatim speech without skips/duplication, seating/prop/exit accuracy across every frame). Never inspect only a post-overlap slice.
  2. **Fix Root Causes in Code First:** Whenever a clip exposes a systemic pipeline/prompt defect (e.g., speaking-overlap voice hijacking, subject-slot drift, spatial contradiction), fix the Go pipeline/prompt code and push before rendering affected downstream clips, then surgically re-render only the defective clip(s) while L4 is warm.
  3. **Post-Batch Seam Audit:** Verify seam pairs (`last_frame[i]` vs `first_frame[i+1]`) across all cuts/joins and re-run `-composite-cinema` (using per-shot segment caching for instant re-export).
- **Release GPU Immediately:** Run `from google.colab import runtime; runtime.unassign()` once verified locally (`~2.73` compute units/hr on L4).
- **Archive Layout & Master Parity Gate:**
  - Store each complete run under `/home/ai/overgo_data/bookstudio/assets/generate_<datetime>/` (`movie_<datetime>.mp4`, `movie_<datetime>.srt`, `assets/`, `video/`, `project_*.json`).
  - Composite with unified `libx264` (`-crf 17`, `-profile:v high`, `-movflags +faststart`) + `48 kHz` stereo AAC (`EBU R128 loudnorm`), asserting `ffprobe` resolution, frame count, and A/V parity (`parity.ok = true`).
