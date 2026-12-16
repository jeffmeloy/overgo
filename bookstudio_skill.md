---
name: bookstudio-h3-production
description: Unified BookStudio production skill for adapting books into continuous cinema-grade MiniMax H3 films — covering structured screenplays, per-clip scoped visual/audio references, single-character & single-room studio assets, official H3 R2V prompt grammar, CFG=1 clean-frame hygiene, 17k+5/17k timing and latent continuations, surgical patching, sampling quality, and A/V master verification.
---

# BookStudio Production Skill (MiniMax H3)

Single authoritative reference for BookStudio screenplay authoring, asset staging, MiniMax H3 prompting, continuity joins, sampling, and master compositing. Consolidates the official MiniMax H3 Base/R2V guides, ComfyUI MiniMax H3 guide, and H3 Continuity Studio v2.2 practices into BookStudio's pipeline contracts.

---

## 1. Asset Policy (Per-Clip Scoped Identity & Staging)

- **Characters (`char-N_card.png`):** Strictly **one single-character card per character** — a 2-panel horizontal sheet pairing a crisp portrait (left) with an identity-locked full-body standing pose (right) of that exact same person (`FLUX.1-Krea` portrait + `FLUX.1-Kontext` full-body). **Never** generate multi-character grids or include temporary story props in character cards.
- **Locations (`loc-N.png`):** Strictly **one single-room empty establishing plate** per location (zero 2×2 split grids, zero people, zero modern anachronisms).
- **Props (`loc-N.png`):** Strictly **one isolated single-object studio still** per key prop (zero hands or extra people).
- **Voice Actors (`char-N_voice.wav`):** Distinct 32 kHz voice-timbre sample per speaking character (`<= 30s`).
- **Strict Per-Clip Scoping:** Every clip passes **only** the active cast, the single room plate, explicit in-shot props (`<= 9` `<Picture N>` total), and **only** the speaking characters' voice WAVs for THAT clip (`<= 3` `<Audio K>` via `ref_audios`). Silent characters never bind `<Audio K>`; absent characters/rooms/props are never passed as context. Every bound `<Picture N>` and `<Audio K>` must be explicitly defined and used.
- **2-Panel Reference Sheet Callout:** When binding a 2-panel character card, explicitly describe both panels in `subject_definitions` (e.g., `from the close-up portrait on the left and full-body standing pose on the right of <Picture 1>`).

---

## 2. Structured Screenplay & Pacing

- **No Literary Direction Prose:** Never write narrator summary or interpretive direction (e.g., *"makes a fatal mistake, prompting a grim check"*) in shot prompts — MiniMax H3 can speak stray prose aloud.
- **Structured Per-Shot Schema:** Every shot defines:
  1. `actor_positions`: Concrete room mark, posture, and gaze/facing for every visible actor (locked across `continuous_latent` shots; no 180° axis flips).
  2. `performance_beats`: Chronological list of `{actor_id, physical_action, emotion, dialog, vocal_tone}` — observable body/hand motion, visible facial expression, and verbatim spoken words only.
  3. `exiting_character_ids`: Explicitly record departures so exited/deceased characters never return as background ghosts.
- **Longer Continuous Clips (`10–15s`):** Target `11–15s` continuous beats (up to H3's `362f` / `15.08s` native window) to preserve acting momentum, faithful verbatim story dialogue (`<= 32` spoken words per `12–15s` clip at `<= 2.4 wps`, `~0.8–1.5s` per physical move/turn), and minimize hard cuts. Never split 1 dialogue line = 1 short cut or drop iconic lines to fit an artificially tiny clip.
- **Pre-Render Lint Gate:** Reject unknown `transition_in` / `mode` names loudly; block truncated dialogue/visual prompts, prose narration tags (`"he said"`, `"she cried"`), speaker-not-in-shot, axis flips, rushed WPM, and CFG=1 FX poison words before spending GPU time.

---

## 3. Official MiniMax H3 R2V Prompt Grammar

Write all six sections in **English** in exact canonical order (keep only `<d>` speech and visible signage in original language):

1. **`subject_definitions:`** — One line per tracked reference. Reuse exact `<Subject N>` numbering everywhere in the box; never define unused subjects.
   - Character/Room/Prop: `<Subject 1> is Mr. White from the close-up portrait on the left and full-body standing pose on the right of <Picture 1>, wearing ...`
   - Standalone frame anchor (only when a picture IS the exact first/last/storyboard frame): `<Picture N> is the first frame of [Shot 1], showing ...`
   - Voice reference (its own line, reusing global speaker ID `(Sx)`): `<Audio 1> is the voice-timbre reference for <Subject 1> (S1), containing a spoken English vocal layer.`
2. **`summary:`** — One short paragraph starting with a bracketed task prefix combining only active roles with ` + `:
   - `[reference generation]`, `[reference generation + audio reference]`, `[video continuation + reference generation + audio reference]`, `[video continuation + keyframe completion]`, etc.
3. **`retention_analysis:`** — One line per label; **zero dialogue `<d>` and zero `(Sx)` speaker IDs**.
   - Visible: `<Subject N> (appears in [Shot 1]): fully_preserved | partially_preserved | attribute_transfer | weak_reference - ...` (`fully_preserved` for cast/props, `partially_preserved` for rooms/sets).
   - Audio timbre: `<Audio K>: reference - its vocal timbre guides the dialogue delivery of <Subject N> without copying the original signal.` (Use `fully_copy` / `partially_copy` only when directly reusing a recording).
4. **`detailed_description:`** — Chronological playback order:
   - Optional 1-sentence clean visual style lead before `[Shot 1]`.
   - `[Shot 1]` starts at `0.00s` with **no timestamp**. Later intra-clip shots open with `At MM:SS.mmm, the camera cuts to...` (or `the view continues without a cut.`). On continuing boxes, timestamps use **H3's clock** = `playback_seconds + carried_frames / 24`.
   - Embed camera motion naturally as an action using H3's vocabulary: `Push In` / `Pull Out`, `Zoom In` / `Zoom Out`, `Pan Left` / `Pan Right`, `Truck Left` / `Truck Right`, `Tilt Up` / `Tilt Down`, `Pedestal Up` / `Pedestal Down`, `Arc Shot`, `Tracking Shot`, `Static Shot`, `POV`, `Roll Clockwise` / `Roll Counterclockwise`, `Shake Slightly` / `Shake Strongly` + optional `with small amplitude` / `with large amplitude` and `at slow speed` / `at fast speed`.
   - **Dialogue & Speakers:**
     - Sequential speaker IDs `(S1)`, `(S2)`, … in **playback order** (not character index); silent characters get no ID; unison = `(S1,S2)`.
     - Speaker ID, visible action, emotion, vocal tone, accent, and voice ref go **outside** `<d>`: `<Subject 1> (S1) leans forward with a wry expression and says in the voice timbre referenced from <Audio 1> with a gruff warm tone, <d>[English] Hark at the wind.</d> <Subject 1> closes his lips.`
     - **Inside `<d>`:** Only `[English]` + verbatim words. No ellipses (`...` hurts intelligibility); no repeated punctuation (`?!?` -> `?`); exactly one terminal mark (`.` `?` `!`) before `</d>`; **no punctuation after `</d>`**.
     - **Mouth-closing rule:** Explicitly state `<Subject N> closes his/her lips.` immediately after every `</d>` so actors stop talking between turns.
     - Voiceover: `says in an off-screen voiceover while on-screen characters' lips remain completely closed.` Cut-off mid-line: `<cutoff>`. On-screen signage uses English double quotes (`"..."`), never `<d>`.
5. **`overall_soundscape:`** — 1–4 sentences of clean diegetic room ambience, weather, and physical foley (`N/A` only if truly silent). No dialogue or score here.
6. **`non_diegetic_music:`** — **`N/A` on all dialogue scenes** so 100% of H3's 32 kHz AudioVAE bandwidth stays on crisp speech and foley; 1–3 sentences of score only on pure silent/montage clips.

---

## 4. CFG=1 Clean-Frame Hygiene (Critical)

Turbo / distilled MiniMax H3 runs at **`CFG=1` with no negative prompt**:
- **No negative wording:** Never write `"no modern items"`, `"without hands"`, or `"empty of people"` — naming a forbidden object summons it. Describe positively what IS in frame.
- **No unsolicited film/analog FX poison words:** Never put `35mm`, `16mm`, `anamorphic`, `film grain`, `grain`, `vignette`, `crackle`, `crackling`, `vintage`, `analog`, `scratches`, `light leak`, `lens flare`, `letterbox`, `VHS`, `CRT`, `flicker`, `flickering`, or `overlay` in prompts, style leads, or soundscape unless vintage FX is explicitly requested. Even `"crackling fire"` or `"flickering lamp"` induces visual crackle/vignette spikes under CFG=1 — write `"warm steady hearth firelight"`, `"low fire whisper"`, and `"steady oil-lamp glow"` instead.
- **No diffusion buzzwords:** Strip `"masterpiece"`, `"8k"`, `"photorealistic"`, `"ultra detailed"`, `"best quality"`.

---

## 5. Timing Grid, Continuations & Joins (24 fps)

- **Exact 24 fps Latent Grid:**
  - **Fresh clip (`cut: true`):** `17k + 5` frames (`>= 22`, max native `362` = `15.08s`): `124, 141, 158, 175, 192, 209, 226, 243, 260, 277, 294, 311, 328, 345, 362`.
  - **Continuing clip (`cut: false`):** `17k` **new** frames (`>= 17`, up to `362 - context_frames`) after frozen `context_frames` (`22, 39, 90, 141` — prefer `90f` / `3.75s` or half-clip latent carry for long chains) + 40 Hz tick-aligned `carry_audio`.
  - Off-grid `exact: true` clips drop tail frames and **cannot** be continued (`cut: false` requires `dropped_frames == 0` and predecessor length `>= context_frames`).
- **Zero-VAE Latent Continuation (`ComfyUI-H3-Motion-Context`):**
  - Prefer **`hold: "masked"`** (Roycho's zero-VAE method via `MiniMaxH3MotionContext` + portable `.safetensors` latents) over pixel MP4 round-trips (`LoadVideo -> AddGuide`), which decode/re-encode pixels on every link, cost extra tokens, and drift color/brightness.
  - Enable **`geiru_drop: true`** across every clip in a chain (drops the previous clip's slightly degraded final `17f` latent cycle so motion stays energetic; set `last_clip: true` on `Trim` for the scene's final clip only).
  - Use **`context_length: 22`** (`0.92s`), **`audio_context_length: 120`** (`5.0s` backwards-reaching reference so *all* speakers' voices stay locked across multi-character dialogue chains), **`sound_release: 12`** (prevents wind/fire pops), and **`Trim(match_tail=true, level_first_frame=false)`** (fixes H3's ~8 ms 40 Hz audio-grid overhang).
- **Chain Prompting Rules (Airlock, Living Hold, No Unions, Dialogue Window):**
  - **Contradictions render as unions:** Never open Clip N+1 with a cast or framing contradicting Clip N's ending — H3 merges both setups together.
  - **Airlock + Living Hold:** When a `continue` clip changes framing/blocking, hold Clip N's closing framing silently for ~1.5–2s with a living micro-action (breath, weight shift, gaze turn — never static, or H3 freezes) before transitioning.
  - **Sampled vs. Delivered Dialogue Window:** Keep all spoken `<d>` dialogue strictly inside `[context_length, length - 17]` of the sampled clip (leaving ~1s silent closing action before the Geiru-dropped tail) so `Trim` never clips the last words of a sentence.
- **Choosing Joins:**
  - **Same scene, continuous action (`cut: false, new_scene: false`):** Carry frozen masked tail latents + backwards-reaching audio; match outgoing pose, framing scale, lighting, and camera speed (never jump wide -> close-up or brake motion across `cut: false`).
  - **Same scene, new camera angle (`cut: true, new_scene: false`):** Fresh clip with visual memory (`cast` when bible exists, `scene_tail` after blocking changed; 5-frame memory on dialogue cuts so old lip motion isn't mimicked).
  - **New location / time / wardrobe (`cut: true, new_scene: true`):** Fresh scene root; prompt establishes the new room/time/look.
- **Surgical Patching (Instead of Full Re-Renders):** When 90% of a clip works and 1–3s fails:
  - Keep saved `.safetensors` video/audio latents. Snap visual `ai_chunk` patches onto the 17f zero-VAE grid (`prefix_start_l % 17 == 0`, `edit_start_l = 17q + 5`, `edit_end_l = 17r`) with binary `0/1` noise masks (`exit_mode`: `keep_ending` or `continue_to_end`).
  - Use CPU `mute`/`duck` (20 ms cosine ramps) or Arm D `ai_audio_only` (40 Hz tick mask, frozen video) for localized sound fixes.

---

## 6. Sampling, Resolution & Video Quality

- **Official Un-Merged Checkpoint First:** Prefer official Comfy-Org **`minimax_h3_ref2va_pruned_int8_convrot.safetensors`** (Hadamard-rotated INT8) over community 6-bit (`w6a8_g32`) Turbo merges, which introduce texture artifacts and moving-hand smears.
- **Native 16:9 Single-Pass Canvas:** Render directly at native **`1344×768` (0.98 MP)** (or `1152×640` if VRAM/time constrained) in a **single pass** (`LatentUpscale: false`). Avoid downscaled Pass 1 (`960×544`) + 3D-conv latent-upscaler 2nd-pass refine, which shrinks R2V reference sheets during Pass 1 and introduces double-pass smear while doubling render time.
- **Official Sampler & Scheduler:** Use **`res_multistep` + `simple`** (matching ComfyUI's official MiniMax H3 blueprint) — avoid stochastic `er_sde / beta` which adds noise artifacts. Use **`20` un-distilled steps** (`UseSpeedLoRA: false`, **no Turbo LoRA**, **no Spectrum** — both soften picture and thicken/muffle 32 kHz audio) for maximum cinema fidelity.
- **Attention & Sparse Hold Speedup:** Default to **dense attention** (`use_sparse_attention: False`). To achieve ~1.7–2× L4 speedup without Turbo-LoRA degradation, enable `BlockSparseAttention` (`sla`, `keep_percent: 35%`, `start_percent: 0.2`, **`end_percent: 0.9`** so final detail steps run 100% dense) **paired with `MiniMaxH3SparseHold(hold_frames=trim_frames, dense_after=24)`** so the entire carried join + 1 second after it always runs 100% dense.
- **32 kHz Native Audio Resample Guard:** H3 natively emits **32 kHz** audio — always probe sample rate and resample explicitly to unified `48 kHz` stereo when compositing (never blind stream-copy concat across mismatched rates).
- **Shot-1 Watch-and-Listen Gate:** Always render **Shot 1 alone**, pull the MP4 locally, and **watch + listen to it directly** to verify zero narration leaks, distinct voice-timbre fidelity, lip sync, character likeness, and artifact-free visual quality before rendering Shots 2..N.

---

## 7. Caching, Compositing & Master Verification

- **Per-Shot Fingerprinting:** Hash `(directed prompt + referenced card/prop/audio hashes + upstream tail-clip hash + W×H + seed)` per shot to skip unchanged segments on resume and auto-flag stale downstream `mode=continue` clips when an upstream clip or card changes.
- **Unified Master Encode Profile:** Single `libx264` `-profile:v high` `-movflags +faststart` + `48 kHz` stereo AAC profile across all branches; build instant packet-copy drafts for review and seam-blended masters for export.
- **Post-Mux `ffprobe` A/V Parity Gate:** Assert exact video frame count, matching A/V stream durations (zero silent drift), and valid audio loudness on every exported `movie_<datetime>.mp4` + per-speaker `.srt` under `/home/ai/overgo_data/bookstudio/assets/generate_<datetime>/`.
