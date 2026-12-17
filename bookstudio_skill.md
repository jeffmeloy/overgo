---
name: bookstudio-h3-production
description: Unified BookStudio production skill for adapting books into continuous cinema-grade MiniMax H3 films on Colab L4 (24 GB) — grounded in comparative empirical benchmarks, covering the recommended PRISM_DMAD_PDMD + 2-Pass 3D-Conv Upscale + Zero-VAE Motion Context + Native H3 Audio stack, structured screenplays with LLM direction, studio card hygiene, official H3 R2V prompt grammar, Colab L4 reliability, and A/V master verification.
---

# BookStudio Production Skill (MiniMax H3 on Colab L4)

Single authoritative reference for BookStudio screenplay authoring, asset staging, MiniMax H3 prompting, continuity joins, Colab L4 execution, sampling, and master compositing. Consolidates official MiniMax H3 R2V / ComfyUI / H3 Continuity Studio v2.2 practices with empirical A/B benchmarks from full 3-Act Colab L4 productions.

---

## 1. Empirical Colab L4 Benchmarks & Recommended Stack

Our north-star baseline is [monkeys_paw_full_v3_krea_cinema_1344x768.mp4](final_output/monkeys_paw_full_v3_krea_cinema_1344x768.mp4) (`proj-20261213-220027-ed96ef`). Comparing it directly against our single-pass `1152×640` + Drama-3 run (`proj-20261216-172006-cbe905`) established exactly what produces cinema-grade video/audio on an NVIDIA L4 (24 GB VRAM / 53 GB RAM):

| Dimension | v3 Baseline (`final_output`, **Best Video & Audio**) | v4 Run (`generate_20261216_081500`, **Best Continuity**) | **Recommended v5 Colab L4 Stack (Best of Both)** |
| :--- | :--- | :--- | :--- |
| **Video Checkpoint & Guider** | `PRISM_DMAD_PDMD_int8` (CFG-distilled) @ `BasicGuider`, `8` steps | `minimax_h3_ref2va_pruned_int8_convrot` (un-distilled) @ `BasicGuider` (`CFG=1`), `20` steps | **`PRISM_DMAD_PDMD_int8.safetensors`** (`8` steps @ `BasicGuider`, `res_multistep` + `simple`) — *never* run un-distilled base weights at `CFG=1` |
| **Resolution & Passes** | **2-Pass 3D-Conv Latent Upscale** (`960×544 → 1344×768`, `6` refine steps @ `0.45`) | Single-pass `1152×640` (`LatentUpscale: false`) | **2-Pass 3D-Conv Latent Upscale** (`960×544 → 1344×768`, `6` refine steps @ `0.45`, keeping Pass-1 audio latent untouched) |
| **Measured Sharpness / Bitrate** | **`1344×768` @ `5.58 Mbps`** (crisp film detail) | `1152×640` @ `2.35 Mbps` (softer) | **`1344×768` @ `~5.5 Mbps`** (CRF 17) |
| **L4 Speed & Cost** | `~12–18 min/clip` (~6h / 19 clips, ~17 compute units) | `29–44 min/clip` (9.1h / 15 clips, ~25 compute units) | **`~14–20 min/clip`** (~4–5h / 15 clips, ~12–15 compute units) |
| **Voice / Audio** | **`minimax-h3-native`** (zero `<Audio K>`) + EBU R128 `48 kHz` `237 kbps` — rich British theatrical acting & room reverb | External `Drama-3` `<Audio 1..3>` WAVs — flat American-tilted delivery, suppressed room acoustics | **`minimax-h3-native`** (zero `<Audio K>` bindings) + `audio_context_length: 120` + EBU R128 `48 kHz` stereo |
| **Clip Continuation** | Pixel MP4 half-overlap (`LoadVideo -> AddGuide`) — caused 5 unintended mid-shot cutaways | **Zero-VAE `MiniMaxH3MotionContext`** (`hold="masked"`, `geiru_drop=true`, `SparseHold`) — **zero cutaways** | **Zero-VAE `MiniMaxH3MotionContext`** (`hold="masked"`, `geiru_drop=true`, `SparseHold`) saving **Pass-1 `960×544` latents** |
| **Visual Assets** | `FLUX.1-Krea` + `Kontext` (rich warm amber/indigo palette, varied wardrobes; had 2×2 room grids) | Single-character 2-panel cards + single-room empty plates (but monochrome black/grey outfits & fedora glitch) | **`FLUX.1-Krea` + `Kontext`** single-character 2-panel cards (hat-free, distinct color palettes) + **single-room empty plates** (amber/indigo lighting) |
| **Direction / Screenplay** | 2-pass `Swift-Qwen4` LLM director (vivid cinematic prose) | Explicit JSON per-clip attributes + fallback template (tight blocking, mechanical prose) | **Structured JSON attributes + Markdown review** polished by **`Swift-Qwen4` LLM director** + pre-render lint gate |

---

## 2. Asset Policy (Per-Clip Scoped Identity, Palette & Hygiene)

- **Characters (`char-N_card.png`):** Strictly **one single-character 2-panel horizontal sheet per character** — crisp portrait (left) paired with an identity-locked full-body standing pose (right) of that exact same person (`FLUX.1-Krea` portrait + `FLUX.1-Kontext` full-body). **Never** use multi-character grids.
- **Wardrobe Contrast & No Detachable Props:** Give each character a **distinct silhouette and color palette** (e.g., brown herringbone tweed, burgundy shawl/cream blouse, dark navy wool, forest-green coat) — avoid dressing multiple characters in monochrome black/grey against beige walls. **Never** put removable accessories (hats, fedoras, glasses not permanently worn) or temporary story props in indoor character cards — H3 will hallucinate duplicate items (e.g., spawning a second hat onto a character mid-shot).
- **Locations (`loc-N.png`):** Strictly **one single-room empty establishing plate** per location (zero 2×2 split grids, zero people, zero modern anachronisms). Bake rich cinematic lighting contrast directly into the room plate (e.g., warm amber hearth firelight vs. cold indigo rain-streaked window).
- **Props (`loc-N.png`):** Strictly **one isolated single-object studio still** per key prop (zero hands or extra people).
- **Strict Per-Clip Scoping (`<= 9` `<Picture N>`):** Every clip passes **only** the active cast for that shot, the single room plate, and explicit in-shot props. Absent characters/rooms/props are never bound as context. Every bound `<Picture N>` must be explicitly defined and referenced.
- **2-Panel Reference Callout:** Always describe both panels in `subject_definitions` (e.g., `from the close-up portrait on the left and full-body standing pose on the right of <Picture 1>`).

---

## 3. Audio Strategy (`minimax-h3-native` Default vs. Optional `<Audio K>`)

- **Default to `minimax-h3-native` (Zero `<Audio K>` Bindings):** MiniMax H3 synthesizes dramatically better acting, British/period accents, emotional inflection, breathing, and natural room reverberation when generating dialogue **natively** without external TTS voice cloning.
  - Specify each character's age, accent, vocal timbre, and emotional delivery **outside `<d>`** in `detailed_description` (e.g., `in a weathered, warm working-class British baritone with wry amusement`).
  - Lock speaker voices seamlessly across continuous chains using `MiniMaxH3MotionContext` with **`audio_context_length: 120`** (`5.0s` backwards-reaching native audio memory).
  - Always enable **`normalize_audio: true`** during compositing so native 32 kHz H3 tracks are resampled to `48 kHz` stereo AAC (`>= 224 kbps`) with EBU R128 loudness normalization.
- **When to Bind `<Audio K>` (Opt-In Only):** Only bind external `ref_audios` (`<= 3` speaking characters per clip, 32 kHz WAV `<= 30s`, silent characters never bound) when the user explicitly requires cloning a specific real person's voice. Dry close-mic TTS samples (Kokoro or flat Drama-3 reads) suppress H3's theatricality and room acoustics; if Drama-3 is ever used, preserve full expressive stage directions (`<= 180` chars in `[...]`, never truncated) and match accent + acoustic space to the scene.

---

## 4. Structured Screenplay, Hybrid LLM Direction & Pacing

- **Two-Layer Authoring (Structure + Prose):**
  1. Author the screenplay in **explicit per-clip JSON** (`actor_positions`, `performance_beats`, multi-speaker `dialogue_turns`, `prop_ids`, `exiting_character_ids`, `entry_state`, `exit_state`, `camera`, `soundscape`) and review via the generated Markdown screenplay before rendering.
  2. Expand each clip into its final H3 prompt using **`Swift-Qwen4` LLM direction** bounded by those structured fields — avoid relying solely on mechanical deterministic templates (`composeFallbackDescription`), which flatten camera feel and physical acting.
- **No Literary Direction Prose:** Never write narrator summary or interpretive commentary (e.g., *"makes a fatal mistake, prompting a grin"*) — MiniMax H3 can speak stray prose aloud. Convert every beat into observable body/hand motion, visible facial emotion, and verbatim spoken words.
- **Longer Continuous Clips (`11–15s`):** Target `11–15s` continuous beats (up to H3's `362f` / `15.08s` native window) to preserve acting momentum and verbatim story dialogue (`<= 32` spoken words per `12–15s` clip at `<= 2.4 wps`, `~0.8–1.5s` per physical move/turn). Never split 1 line = 1 short cut.
- **Explicit Departures & Axis Lock:** Populate `exiting_character_ids` so departed/deceased characters never reappear as background ghosts; keep `actor_positions` consistent across `continue` shots (zero 180° axis flips).
- **Pre-Render Lint Gate:** Reject unknown `transition_in` / `mode` names loudly; block truncated dialogue/prompts, narration tags (`"he said"`, `"she cried"`), speaker-not-in-shot, axis flips, rushed WPM, and CFG=1 FX poison words before spending GPU time.

---

## 5. Official MiniMax H3 R2V Prompt Grammar & CFG=1 Clean-Frame Hygiene

Write all six sections in **English** in exact canonical order (keep only `<d>` speech and visible signage in original language):

1. **`subject_definitions:`** — One line per tracked reference; reuse exact `<Subject N>` numbering everywhere; never define unused subjects.
   - Character/Room/Prop: `<Subject 1> is Mr. White from the close-up portrait on the left and full-body standing pose on the right of <Picture 1>, wearing a brown herringbone tweed jacket and dark waistcoat.`
   - Optional voice ref (only when `<Audio K>` is explicitly used): `<Audio 1> is the voice-timbre reference for <Subject 1> (S1), containing a spoken English vocal layer.`
2. **`summary:`** — One short paragraph starting with a bracketed task prefix combining only active roles (`[reference generation]`, `[video continuation + reference generation]`, adding `+ audio reference` only when `<Audio K>` is bound).
3. **`retention_analysis:`** — One line per label; **zero `<d>` dialogue and zero `(Sx)` speaker IDs**. Use `fully_preserved` for cast/props and `partially_preserved` for rooms/sets.
4. **`detailed_description:`** — Chronological playback order:
   - Optional 1-sentence clean visual style lead before `[Shot 1]`.
   - `[Shot 1]` starts at `0.00s` with **no timestamp**. Intra-clip transitions use `At MM:SS.mmm, ...` on **H3's clock** (`playback_seconds + carried_frames / 24` on continuing clips).
   - Embed camera moves naturally using H3's vocabulary: `Push In` / `Pull Out`, `Zoom In` / `Zoom Out`, `Pan Left` / `Pan Right`, `Truck Left` / `Truck Right`, `Tilt Up` / `Tilt Down`, `Pedestal Up` / `Pedestal Down`, `Arc Shot`, `Tracking Shot`, `Static Shot`, `POV`, `Roll Clockwise` / `Roll Counterclockwise`, `Shake Slightly` / `Shake Strongly` + optional `with small/large amplitude` and `at slow/fast speed`.
   - **Dialogue & Speakers:** Sequential `(S1)`, `(S2)`, … in **playback order** (silent characters get no ID; unison = `(S1,S2)`). Put speaker ID, physical action, facial emotion, accent, and vocal tone **outside** `<d>`. Inside `<d>`: `[English]` + verbatim words only; no ellipses (`...`), no repeated punctuation (`?!?` → `?`), exactly one terminal mark (`.` `?` `!`) before `</d>`, and **no punctuation after `</d>`**.
   - **Mouth-closing rule:** State `<Subject N> closes his/her lips.` immediately after every `</d>` so actors stop talking between turns. Voiceover: `says in an off-screen voiceover while on-screen characters' lips remain completely closed.`
5. **`overall_soundscape:`** — 1–4 sentences of clean diegetic room ambience, weather, and physical foley (`N/A` only if truly silent).
6. **`non_diegetic_music:`** — **`N/A` on all dialogue scenes** so 100% of H3's 32 kHz AudioVAE bandwidth stays on speech and foley; 1–3 sentences of score only on silent/montage clips.

**CFG=1 Clean-Frame Hygiene (Critical — `BasicGuider` has no negative prompt):**
- **Positive wording only:** Never write `"no modern items"`, `"without hands"`, or `"empty of people"` — naming a forbidden object summons it.
- **Zero unsolicited analog/film FX poison words:** Never put `35mm`, `16mm`, `anamorphic`, `film grain`, `grain`, `vignette`, `crackle`, `crackling`, `vintage`, `analog`, `scratches`, `light leak`, `lens flare`, `letterbox`, `VHS`, `CRT`, `flicker`, `flickering`, or `overlay` in prompts or soundscape unless vintage FX is explicitly requested. Even `"crackling fire"` or `"flickering lamp"` triggers visual artifact spikes under `CFG=1` — write `"warm steady hearth firelight"`, `"low fire whisper"`, and `"steady oil-lamp glow"` instead.
- **No diffusion buzzwords:** Strip `"masterpiece"`, `"8k"`, `"photorealistic"`, `"ultra detailed"`, `"best quality"`.

---

## 6. Sampling, 2-Pass Upscale, Timing Grid & Zero-VAE Continuations

- **Guider–Checkpoint Match (Critical Lesson):**
  - BookStudio's ComfyUI graph uses **`BasicGuider` (`CFG=1`)**. Always pair `BasicGuider` with a **CFG-distilled checkpoint** — specifically **`PRISM_DMAD_PDMD_int8.safetensors`** (`8` steps, `res_multistep` + `simple`, `UseSpeedLoRA: false`).
  - **Never** run un-distilled `minimax_h3_ref2va_pruned_int8_convrot.safetensors` through `BasicGuider` (`CFG=1`) — it runs ~2.5× slower (`20` steps) AND looks noticeably softer/washed out due to zero classifier-free guidance. (Only use un-distilled `int8_convrot` if you explicitly switch the graph to a true `CFGGuider` with `CFG > 1` + empty negative conditioning.)
  - Avoid community 6-bit (`w6a8_g32`) Turbo merges and Spectrum/Turbo LoRAs on top of already-distilled weights (they smear moving hands and thicken 32 kHz audio).
- **2-Pass Learned 3D-Conv Latent Upscale (`960×544 → 1344×768`):**
  - **Pass 1 (`960×544`, `8` steps):** Fast full-scene motion + lip-synced 32 kHz stereo audio (`audioSourceAV`).
  - **Pass 2 (`MiniMaxH3LatentUpscaleWithModel` with `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` → `1344×768`, `6` steps @ `denoise=0.45`):** Refines video detail to crisp `1344×768` (`~5.5 Mbps`) while preserving Pass 1's untouched audio latent (`LTXVSeparateAVLatent` separates Pass-2 video + Pass-1 audio).
- **Zero-VAE Continuation (`ComfyUI-H3-Motion-Context`) + 2-Pass Handoff Rule:**
  - Use **`hold: "masked"`** (portable `.safetensors` latents) over pixel MP4 `LoadVideo -> AddGuide` round-trips, which cause mid-shot cutaways and color/brightness drift.
  - Enable **`geiru_drop: true`** across every link in a chain (`last_clip: true` on `Trim` for the scene's final clip only), **`context_length: 22`** (`0.92s`), **`audio_context_length: 120`** (`5.0s`), **`sound_release: 12`**, and **`Trim(match_tail=true, level_first_frame=false)`**.
  - **Pass-1 Latent Handoff Invariant:** When combining `UseMotionContext` with 2-Pass Latent Upscale (`960×544 → 1344×768`), **`MiniMaxH3MotionContextSaveLatent` MUST save the Pass-1 (`960×544`) AV latent** (node `60`), NOT the Pass-2 (`1344×768`) refined latent (node `87`), so Clip N+1's Pass-1 matches spatial dimensions cleanly while Pass-2 still refines each delivered clip to `1344×768`.
- **Sparse Attention Speedup Without Seam Breaks:**
  - Pair `ModelAttentionBackend("comfy kitchen attention")` + `BlockSparseAttention` (`selection: "sla"`, `keep_percent: 35.0`, `start_percent: 0.2`, **`end_percent: 0.9`** so final detail steps run 100% dense, `sink_conditioning: "exact_kv_and_rows"`) with **`MiniMaxH3SparseHold(hold_frames=trim_frames, dense_after=24)`** so the entire carried join plus 1 second after it always runs 100% dense.
- **Exact 24 fps Latent Grid & Chain Prompting:**
  - **Fresh clip (`cut: true`):** `17k + 5` frames (`>= 22`, max native `362` = `15.08s`): `124, 141, 158, 175, 192, 209, 226, 243, 260, 277, 294, 311, 328, 345, 362`.
  - **Continuing clip (`cut: false`):** `17k` new frames after frozen `context_length` (`dropped_frames == 0`).
  - **Airlock + Living Hold (No Unions):** Never open Clip N+1 contradicting Clip N's closing cast/framing (H3 merges contradictions as unions). If reframing across `continue`, hold Clip N's closing framing silently for ~1.5–2s with a living micro-action (breath, weight shift, gaze turn) before moving.
  - **Sampled vs. Delivered Dialogue Window:** Keep all `<d>` speech inside `[context_length, length - 17]` so `Trim` + `geiru_drop` never clips the last word of a sentence.
  - **Surgical Patching:** Keep saved `.safetensors` latents; snap visual `ai_chunk` patches onto the 17f grid (`prefix_start_l % 17 == 0`, `edit_start_l = 17q + 5`, `edit_end_l = 17r`) or use Arm D `ai_audio_only` / CPU 20 ms cosine `mute`/`duck` for localized sound fixes instead of full re-renders.

---

## 7. Colab L4 Operations, Reliability & Cost Playbook

- **Keep the Runtime Alive (Foreground Pure-Python Cell):**
  - **Never** run multi-hour batch renders via background `nohup` while notebook cells sit idle — Colab recycles idle GPU runtimes after ~90 minutes.
  - **Never** use `%%bash` for long renders — it buffers stdout until exit. Run the driver inside a **foreground pure-Python cell** reading `subprocess.Popen` stdout line-by-line with `flush=True` plus a 60s heartbeat thread (`[HB +Xm] stage=... clip=...`), which reliably sustains 9+ hour L4 runs with live passive progress inspection.
- **Mandatory ComfyUI Launch Flags:**
  - Launch with `--lowvram --max-upload-size 512 --disable-auto-launch`. Without `--max-upload-size 512`, 15s zero-VAE `.safetensors` motion latents (`>100 MB`) fail with `HTTP 413 Request Entity Too Large`.
- **Provisioning & API Pitfalls:**
  - Guard `apt-get` (`command -v aria2c >/dev/null && command -v ffmpeg >/dev/null || ...`) — Ubuntu mirror syncs transiently fail with exit 100.
  - Explicitly set `"loras": []` in `project.json` when optional film LoRAs aren't provisioned on a fresh VM (default catalog entries fail validation if missing on disk).
  - Never call `json.loads()` on ComfyUI's `/free` response (it returns an empty HTTP 200 body).
  - BookStudio's `Store` persists projects at `{DATA_DIR}/{proj_id}/project.json` (not `{DATA_DIR}/projects/...`).
- **Shot-1 Watch-and-Listen Gate:** Always render **Clip 1 alone** first, pull the MP4 locally, and **watch + listen to it directly** to confirm sharpness, lighting, likeness, zero narration leaks, and natural British/theatrical audio before launching Clips 2..N.
- **Incremental Checkpointing (`<= 35 min` Cadence):** Upload each completed clip immediately and pull it locally every `<= 35` minutes (`tmpfiles.org` expires uploads after 60 minutes). Archive `project.json` alongside the clips so any run is resumable.
- **Release the GPU Immediately When Done:** Colab L4 burns `~2.73` compute units/hr even while idle. As soon as all clips, `project.json`, and the composited movie are verified on local disk, execute `from google.colab import runtime; runtime.unassign()`.

---

## 8. Caching, Compositing, Archiving & Master Verification

- **Per-Shot Fingerprinting:** Hash `(directed prompt + referenced card/prop/audio hashes + upstream tail-clip hash + W×H + seed)` per shot to skip unchanged segments on resume and auto-flag stale downstream `mode=continue` clips whenever an upstream clip or card changes.
- **Unified Master Encode Profile:** Single `libx264` (`-crf 17`, `-profile:v high`, `-movflags +faststart`) + resampled **`48 kHz` stereo AAC (`>= 224 kbps`, EBU R128 loudnorm)** across all compositor branches (never blind stream-copy concat across mismatched 32 kHz / 48 kHz streams).
- **Post-Mux `ffprobe` A/V Parity Gate:** Assert exact `width×height`, video frame count, `48000 Hz` stereo audio, matching A/V stream durations (zero silent drift), and valid audio loudness on every exported master.
- **Canonical Generation Archive Layout:** Store every complete run under `/home/ai/overgo_data/bookstudio/assets/generate_<datetime>/` containing:
  - `movie_<datetime>.mp4` and `movie_<datetime>.srt`
  - `assets/` (all single-character cards, single-room plates, prop stills, and any optional voice WAVs)
  - Individual rendered clips (`video/`), `project_*.json`, and screenplay `.json` / `.md`.
