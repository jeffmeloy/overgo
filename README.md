# Overgo

Overgo runs, trains, evaluates, and composes AI models in Go and CUDA. Its
browser workbench, command-line tools, and HTTP APIs share execution components
and an artifact store. Recipes bind models, tasks, and execution policy;
OvergoDB retains inputs, results, and lineage.

The goal is recursive self-improvement: measured outcomes improve model
capability and the process that develops it. An improvement is one a user sees
on the [scorecard](#measured-improvement). Operators set goals, budgets, and
stop conditions; agents propose changes; executable policy checks admission,
verification, and activation.

[At a glance](#at-a-glance) · [Capabilities](#capabilities) ·
[Architecture](#architecture-and-state) · [Quick start](#quick-start) ·
[Media Studio](#media-studio) · [Control vectors](#experimental-control-vectors) ·
[Measured improvement](#measured-improvement) · [Training](#training) ·
[Development](#development-and-verification) · [References](#references)

## At a glance

<!-- summary: go run ./cmd/validate -readme writes it from the newest scorecard record -->
Derived from `scorecard-20261226T005756Z` (commit `b60df57e3193`, measured on linux (linux/amd64) alone):

- **Active coverage:** 41 served models across 14 tasks, plus 10 active training recipes.
- **Reliability:** 52 of 52 measured rows recorded 0% failures across their newest window.
- **Text throughput (warm):** up to 548 tok/s decode (`Qwen2.5-0.5B`); up to 64,588 tok/s 4K prompt processing (`Qwen2.5-0.5B`).
- **Top text quality:** `MMLU-Pro` 0.681 (`Qwen3.8 Flash Next`).
- **Fastest user-size video clip:** 16.4 s (`LiveEdit`).
<!-- end of the summary -->

## Capabilities

Available operations depend on the active model, recipe, backend, and
workspace. The [compatibility matrix](docs/COMPATIBILITY.md), the model catalog
(`go run ./cmd/validate -models`), and the
[training report](docs/TRAINING_COMPATIBILITY.md) record verification scope and
separate bounded smoke runs from broader claims.

| Area | Operations |
| --- | --- |
| Serving | Chat, generation, embeddings, reranking, sequence scoring, streaming, constrained output, prompt caching, live model switching |
| [Media Studio](#media-studio) | Image variations, video continuation, soundtracks, recording-driven performances, shot editing and long-form BookStudio projects |
| Media and structured data | Image and video generation (including Wan 2.1 1.3B T2V, InP, Control, and Camera), video editing, speech synthesis, transcription, vision QA, time series, tabular execution |
| Model lifecycle | GGUF and safetensors intake, Hugging Face integration, conversion, quantization, inspection, construction, adapters, composition |
| Training | Token prediction, DPO, GRPO, host and CUDA execution, Muon, checkpoint and resume |
| Evaluation | Benchmarks, reference comparisons, long-context and retrieval checks, ablations, quality, throughput, and memory measurements |
| Agents and workflows | Registered tools, typed workflows, authorization, receipts, schedules, peers, recovery |

The server embeds the workbench; no client build is needed. Native,
OpenAI-compatible, and Anthropic-compatible APIs share one server; the
[API manifest](docs/api_manifest.json) inventories commands, routes,
authentication, and document contracts.

## Architecture and state

Recipes declare architecture, tensors, components, and execution policy; shared
inference and training components execute them. Profiles cover dense,
mixture-of-experts, recurrent, hybrid, encoder, diffusion, and multimodal
programs. Pinned references are [llama.cpp](https://github.com/ggml-org/llama.cpp),
audio.cpp, and [Transformers](https://github.com/huggingface/transformers);
provenance and license records accompany ported capabilities.

OvergoDB retains artifacts, recipes, runs, measurements, decisions,
checkpoints, and active versions under one `OVERGO_DATA_ROOT` directory
(`overgodb-store`, `models`, `datasets`, `checkpoints`, `references`,
`scorecards`, `scratch`). Content identities bind results to their inputs for
reuse, comparison, resume, and rollback. Evaluation retains responses and
protocols, so a compatible run carries forward instead of repeating.

![Overgo architecture and improvement loop](docs/assets/overgo-platform-technical-architecture.png)

[Editable SVG](docs/assets/overgo-platform-technical-architecture.svg) ·
[Figure definition](docs/assets/overgo_graphic.json)

## Quick start

Linux amd64 (Go 1.27) is the actively tested platform. Windows amd64 builds and
vets in preflight (`GOOS=windows go vet`), but has not been run-tested since
2026-12-05 (see [Colab](colab/README.md) for Google Colab GPU setup). GPU
execution requires an NVIDIA CUDA driver; bundled kernels target compute
capability 8.0/8.9 or newer (see [kernels](kernels/README.md)).

Point `OVERGO_DATA_ROOT` at one data folder for the store, models, datasets,
checkpoints, and scorecards:

```bash
export OVERGO_DATA_ROOT=/path/to/overgo_data
go run ./cmd/server -listen 127.0.0.1:8080
```

```bash
export OVERGO_DATA_ROOT=/path/to/overgo_data
./overgo_gui.sh                                  # build, start, open the workbench
./overgo_gui.sh "" -training -model-builder      # enable training & builder workspaces
```

The launcher builds the server and the model-swap proxy and opens
[the workbench](http://localhost:8080/). The model picker switches the served
model live; Library registers local models or configures a hosted provider.
Flags after the model reach every served child, so enabled workspaces survive
model switches. Conversation fine-tuning and `cmd/train` routes need no recipe;
other training and construction need their registered inputs and recipes.

A model runs from its own files whether or not anything has verified it: the
prototype its architecture selects, sized by its metadata or `config.json`, and
the template and sampling they declare. The catalog, each response and each
attempt's record say whether it is verified. Directories run for the `llama`,
`qwen2` and `qwen3_5` model types; other architectures run from a GGUF file.

For Muse Glimmer 1.5 30B, select `Muse-Glimmer-1.5-30B-Q6_K.gguf`. The
verified chat settings are `temperature: 1`, `top_p: 0.95` and `top_k: 64`.
Set `chat_template_kwargs.reasoning_effort` on `/v1/chat/completions` or
`reasoning.effort` on `/v1/responses`. The template maps low, medium and
high to strengths 8, 32 and 256. Set the output token limit separately.
The server uses full-precision KV by default. The experimental int8 cache
saved memory but changed two close token choices in the initial comparison.
The [reference checks](docs/COMPATIBILITY.md) cover output accuracy.
The [Glimmer Forge RTX 3090 targets](internal/parity/testdata/glimmer_forge.json)
remain performance goals. On a 48 GiB RTX 4090 D, an experimental Q8_0
drafter started with seven guesses and expanded to fifteen after two
fully accepted rounds. All 20 outputs matched plain decoding. Median
greedy throughput after the first token was 57.88 tokens/s on zero-entropy
and 134.66 on code edit. The five-guess control reached 56.71 and 72.28.
Both workloads fell short of the published 24 GB RTX 3090 minimums of
261.2 and 938.6 tokens/s with Forge’s UD-Q4_K_XL profile. The experimental
drafter stays off in serving.

In a separate host replay of the saved code edit, the
suffix drafter matched 176 of 191 tokens after the first pick using the
prompt, compared with 8 using output alone. With a 64-row cap, the 15
verification passes would need to average at most 13.57 ms each to reach
938.6 tokens/s. The zero-entropy prompt yielded no suffix matches. This
replay measures token reuse only. It does not change serving defaults.

For image prompts, add
`-mmproj /path/to/Muse-Glimmer-1.5-30B-GGUF/ggml-org/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`
to the server command. The projector follows inference placement unless
you set `-mmproj-cuda` explicitly. Budget about 2.1 GiB of additional device
memory for the tested 224 × 224, 476 × 476 and 504 × 280 images.

The server binds to loopback by default; see [SECURITY.md](SECURITY.md) for
authentication and network settings.

![The overgo page: a conversation with a served model](assets/e3727ed4aea531f174d31154fed34cc35d7daa2c5eea81a9fdb80533961401ae.png)

![The overgo page: a series forecast on the Generate tab](assets/8a8cc09c78c5f5c04fd00a00c0ef60d4f520a886aeadf4408571e52c8cff926d.png)

The same page on a phone:

![The overgo page on a phone: a conversation](assets/86020841d57f404050f3664251f5711acad964b1c0ae5845813e7bb2cd18d4a1.png) ![The overgo page on a phone: a series forecast](assets/06c7b25066be68413ee49ae239d647cab47ed3089e8c3c2dfc8ff560b1e7a124.png)

Opening the workbench moves 227 kB in 47 requests and opening it again 27 kB in
46; when the measuring began an open moved 621 kB and a second open 621 kB (the
first and last lines of [the page-open
record](docs/verification/webui-load.jsonl)). Those page-open measurements were
recorded on Windows 11.

### Spoken replies in Chat

With transcription and speech synthesis available, turn on **Voice turns**
and press **Dictate**. Chat sends the transcript when you stop speaking
and reads the reply aloud. Press the microphone during playback to
interrupt and start your next turn.

For a picture with the voice, choose **Live avatar** and select a PNG or
JPEG portrait you have permission to animate. **Fast preview** uses
192 × 256 frames. Interrupting a turn stops its audio and picture together.
Leave **Live avatar** off for audio alone. Check lip timing before using
a preview in a finished video.

### Generate stereo audio

With a verified ACE-Step 1.5 Turbo recipe active, send a caption and a
duration in whole seconds to `POST /v1/audio/generations`. The response
contains a 48 kHz stereo WAV. Its `X-Overgo-Artifact` header identifies
the saved recording. Use the same server credentials as for speech.

```bash
curl --fail-with-body http://127.0.0.1:8080/v1/audio/generations \
  -H "Authorization: Bearer $OVERGO_API_KEY" -H 'Content-Type: application/json' \
  -d '{"caption":"Felt piano and brushed snare","instrumental":true,"duration":30,"seed":40219}' \
  -o take.wav
```

For vocals, omit `instrumental` and supply optional `lyrics` and a two-letter
`vocal_language` such as `en` or `pt`. English is the default. The other
defaults are 120 BPM, C major and 4/4. Set `bpm`, `keyscale` and
`timesignature` to change them. The only supported `schedule` is
`turbo-8-shift-3`. The service accepts 1–180 seconds.

Vocal requests use `planner: "sampled"` by default. Set `seed` to repeat
a take. The two 30-second numerical reference comparisons use
`planner: "greedy"`, which can repeat silent codes on longer vocals.
Instrumentals and requests with supplied `audio_codes` skip the planner.
The WAV encoder reduces both channels together when a peak would clip.

The scorecard counts a complete recording as first output. Planning and
replaying a saved WAV do not count as new recordings. The 30- and
60-second development checks compare cold and resident runs, measure
each channel after removing its DC offset and check lyrics with two
speech recognizers. Listen for missed words, unwanted vocals and
distortion before using a take. These checks leave held-out quality open.

An authenticated MCP client can discover active, verified music recipes
with `tools/list` at `/mcp`. Call the returned `audio-generation_…` tool
with the recording controls above. It returns the job status, run ID and
output artifact IDs. Disconnecting cancels an unfinished call. Refresh
the tool list after switching recipes.

Fantasi discovers active music recipes at `/local-ai/models.json` with
the configured bearer token. Under `/local-ai/{recipe}/`, send vocals to
`POST lm`, then pass the first song from the result unchanged to
`POST synth`. The planner creates five audio codes per second from the
caption and any lyrics you supply. Leave lyrics blank for caption-only
conditioning. It does not write new lyrics. For an instrumental, send
just the caption and duration to `POST synth`.

Both requests return a job ID. Poll `GET job?id=…` until `done`, then
append `&result=1` to fetch the result. Use `POST job?id=…&cancel=1` to
stop a job. The first multipart part of the synthesis result is an MP3
encoded by FFmpeg with `libmp3lame`. Overgo keeps the stereo WAV and the
plan it came from. With one active music recipe the same routes work
at the server root.

## Measured improvement

`go run ./cmd/validate -scorecard` prints the user scorecard for every
activated model and task: time to first output, throughput, held-out quality,
failures, load time, peak device memory, and setup steps. Each value is read
from the store, or listed as a gap with its reason.

One improvement cycle (`go run ./cmd/loop -improve`) first runs the checks its
measurements depend on: each measurement's preflight, which names any measurement
whose prerequisites are missing, and the longer test runs, which stop the cycle
if one fails. It then runs the validations
the scorecard waits on (long-form guards, serving, media, training and projection
proofs, held-out benchmarks that replay their newest record), publishes the
scorecard, and files each decline and each open gap as a plan row. There is no
passed state: progress is each scorecard cell compared with its previous
measurement.

### Loop count and cache compaction

On the RTX 4090 D, a second loop gave Dory2.0 4B Q8_0 its largest
accuracy gain on both multiple-choice draws. With the default per-loop
cache, correct answers rose from 462 to 552 out of 1,209 on MMLU-Pro
and from 207 to 267 out of 577 on BBH. GPU seconds per correct answer
also rose, from 0.282 to 0.332 and from 0.329 to 0.365, respectively.
The [comparison](internal/evaluation/loop_cost_model_test.go) charges
every answer and excludes model loading. It uses short greedy answers
and gives no estimate for long-form generation.

The Qwen3.5-4B LPCompact selector needs at least 65,536 cached tokens
at both 4× and 8× compression. The longest of 1,147 requests from the
137 [AMI meetings with linked summaries](cmd/evaluate/compaction_model_test.go)
had 13,131 tokens. No request qualified for a comparison of accuracy,
memory or speed.

### Transferring a prompt between models

In the [LPBridge experiment](cmd/evaluate/bridge_trial_model_test.go),
Qwen3.5-4B read 16,384 tokens and handed its translated state to
Qwen3.8-27B. On an RTX 4090 D, median time to the first token fell from
24.57 seconds to 15.70 seconds across five alternating pairs. Both GGUF
models were already loaded. The first token differed in all five pairs.

On eight 2,048-token AMI meeting excerpts, neither the translated state
nor a different team's state reproduced the 27B model's next eight
tokens on any excerpt. In a separate follow-up, each excerpt started
with its meeting ID. When asked for that ID after transfer, both the
27B model reading the text and the bridge returned 8 of 8 correct IDs.
The wrong-history control returned 0 of 8. Three of the eight correct
answers differed only in their end marker. The bridge remains
evaluation-only.

### Repair token use

On [24 development repairs](cmd/evaluate/lptune_model_test.go), Qwen4-35B-A3B
kept 3 fixes after independent checks in each of three runs. The published
LPTune edit used 164,041 output tokens, compared with 187,765 with the
edit off and 167,006 with the edit shuffled within each head. The totals
include failed attempts. Neither reduction met the paired test threshold
of 0.05 (one-sided p = 0.216 and 0.431). The edit stays off.

### Served models

Every model with an active recipe, as the newest scorecard record measured it on
the reference PC (Ryzen 9 9950X, NVIDIA RTX 4090 D 48 GiB, Linux; see Quick
start for Windows status), every row served and scored locally. Each part
`go run ./cmd/validate -readme` writes names the record it is read from and the
commit that record was published at. A record holds only readings its own
machine took, each cell's newest, which can be older than the record; its file,
under `scorecards` in the data root, keeps the commit and environment each
serving reading was taken under. Modality is the
kind of data a model works in; input → output is what a request gives it and
what it answers. Held-out quality is each reading the scorecard shows first for
one of the model's tasks, with its standard error, the cases it rests on, the
answers it counted wrong because they named no option, what a constant answer
scores on a TIFA reading, where a reading does not clear a constant answer, and
where it is not a measure of what the model is for (the scorecard says what it
measures instead). Peak device memory is the most a measured
attempt held on the card; "host" marks a model that runs on the CPU, and — a
cell this record did not measure, whose reason the scorecard gives. Speed
follows the table. The full scorecard, with failure rate, load time and setup
steps, is `go run ./cmd/validate -scorecard`; beyond these active models,
registered architecture profiles are listed by `go run ./cmd/validate -models`.

<!-- served-model table: go run ./cmd/validate -readme writes it from the newest scorecard record -->
Read from the record `scorecard-20261226T005756Z`, published at commit `b60df57e3193`.

| Model | Modality | Input → output | Held-out quality | Peak device memory |
| --- | --- | --- | --- | --- |
| Qwen3.8 Flash-Next (80B MoE, UD-IQ4_XS) | text, vision-language | text → text; image → text | MMLU-Pro 0.681 ±0.013 on 1,209 cases; video caption matching 0.906 ±0.036 on 64 cases | 46.6 GiB |
| Qwen3.8-27B (Q6_K) | text, vision-language, video-language | text → text; image or video → text | MMLU-Pro 0.629 ±0.014 on 1,209 cases; video caption matching 0.922 ±0.034 on 64 cases | 25.4 GiB |
| Qwen3.5-9B (Q8_0) | text | text → text | — | 11.6 GiB |
| Qwen3.5-4B | text | text → text | MMLU-Pro 0.501 ±0.014 on 1,209 cases | 10.3 GiB |
| gemma-4-12B-it (fp8, its own files) | text | text → text | MMLU-Pro 0.485 ±0.014 on 1,209 cases | 18.2 GiB |
| gemma-4-12B-it (bf16, its published files) | text, vision-language | text → text; image → text | IFEval 0.891 on 55 cases | 26.3 GiB |
| gemma-4-E4B-it | text, vision-language, audio-language | text → text; audio or image → text | MMLU-Pro 0.413 ±0.014 on 1,209 cases; image caption matching 0.859 ±0.043 on 64 cases | 19.6 GiB |
| Bonsai-27B (Q1_0) | text | text → text | MMLU-Pro 0.393 ±0.014 on 1,209 cases | 8.5 GiB |
| MiniCPM5-1B | text | text → text | MMLU-Pro 0.285 ±0.013 on 1,209 cases | 3.5 GiB |
| Qwen2.5-0.5B (f16) | text | text → text | MMLU-Pro 0.182 ±0.011 on 1,209 cases | 2.0 GiB |
| qwen25-05b-judged-proof (trained from Qwen2.5-0.5B) | text | text → text | MMLU-Pro 0.17 ±0.011 on 1,209 cases | 2.9 GiB |
| qwen25-05b-linux-abf3e440cf2c66e0 (local checkpoint from Qwen2.5-0.5B) | text | text → text | MMLU-Pro 0.172 ±0.011 on 1,209 cases | 2.0 GiB |
| qwen25-05b-order-25 (trained from Qwen2.5-0.5B) | text | text → text | MMLU-Pro 0.176 ±0.011 on 1,209 cases | 2.9 GiB |
| Unlimited-OCR (bf16) | text, vision-language | text → text; image → text, row by row | BBH 0.3 ±0.019 on 577 cases, within its noise of a constant answer | 8.9 GiB |
| Carbon-500M (f16) | genomic | DNA sequence → DNA sequence | DNA perplexity 910 on 128 cases | 1.7 GiB |
| Fractale-350M-base | text | text → text, carrying notes between chunks | WikiText-2 perplexity 119 on 64 cases, not a measure of what the model is for | host |
| needle | function calling | text → function call | BFCL simple calls 0.255 ±0.022 on 400 cases | host |
| Hy-Embodied-RxBrain-1.0 | vision-language | image + question → answer | frame description matching 0.633 ±0.03 on 256 cases, not a measure of what the model is for | 3.5 GiB |
| Krea-2-Turbo | text-to-image | text → image | TIFA (reordered choices) 0.908 ±0.014 on 402 cases, a constant answer scores 0.4478 | 30.9 GiB |
| SenseNova-U1-8B-MoT-Infographic-V3 | text-to-image | text → image (infographics) | TIFA (reordered choices) 0.913 ±0.014 on 402 cases, a constant answer scores 0.4478, not a measure of what the model is for | 31.9 GiB |
| SimpleDiffusion-TensorProductAttentionRope | image generation | noise → image, no caption | no held-out measure applies | 0.6 GiB |
| MOSS-Image-SFT | text-to-image | text → image; [trains adapters](docs/MOSS_IMAGE.md) | TIFA (reordered choices) 0.923 ±0.013 on 402 cases, a constant answer scores 0.4478 | 13.9 GiB |
| Un-0 | image generation, video generation | class → 8×8 picture or 12-frame clip (a 120 kB toy model) | no held-out measure applies | host |
| Wan2.1-T2V 1.3B | text-to-video | text → video | questions about the caption 0.814 ±0.025 on 237 cases | 9.6 GiB |
| Wan2.1-Fun-1.3B-InP | video generation | start/end image + text → video | no held-out measure applies | 10.3 GiB |
| Wan2.1-Fun-1.3B-Control | video generation | video + text → video (depth-guided redraw) | no held-out measure applies | 12.9 GiB |
| Wan2.1-Fun-1.3B-Camera | video generation | image + camera move + text → video | no held-out measure applies | 11.0 GiB |
| Self-Forcing (Wan2.1-T2V 1.3B, distilled) | text-to-video | text → video | no held-out measure applies | 29.2 GiB |
| LiveEdit | video editing | video + instruction → video | questions about the edit 0.844 ±0.045 on 64 cases | 15.2 GiB |
| MiniMax H3 (BookStudio) | video generation | text → video clip | no held-out measure applies | 44.2 GiB |
| Wan2.1 VAE | video autoencoder | video frame → frame (reconstruction) | mean squared pixel error (8-bit levels, 480 × 832) 8.43 on 128 cases | 2.8 GiB |
| ViTXL_n08 | image autoencoder | image → image (reconstruction) | mean squared pixel error (8-bit levels, 256 × 256) 763 on 128 cases | host |
| webssl-dino300m-full2b-224 | image embedding | image → embedding | scene retrieval 0.458 ±0.023 on 483 cases | host |
| webssl-dino-to-rae-bridge | image autoencoder | image → image through a fitted bridge | mean squared pixel error (8-bit levels, 256 × 256) 1,197 on 128 cases | host |
| granite-speech 470M | speech recognition | speech → text | LibriSpeech test-clean word error rate 0.00908 ±0.004 on 64 cases | 1.0 GiB |
| nemotron-3.5-asr-streaming-0.6b | speech recognition | speech → text, streaming | LibriSpeech test-clean word error rate 0.0193 ±0.0054 on 64 cases | host |
| pocket-tts | speech synthesis | text → speech | word error rate (re-transcribed) 0.0216 on 64 cases | host |
| Drama 3 (4 bpw, K256) | speech synthesis | text → speech | no held-out measure applies | 17.7 GiB |
| timesfm-2.5-200m | time series | numeric series → forecast | mean absolute error 2.47 on 30 cases | host |
| timesfm-3.0 | time series | numeric series → forecast | mean absolute error 2.18 on 30 cases | host |
| tabfm-1.0.0 | tabular | table → class | Credit-G accuracy 0.756 ±0.02 on 480 cases | host |
<!-- end of the served-model table -->

<!-- training line: go run ./cmd/validate -readme writes it from the training specifications and the newest scorecard record -->
Training, by the strongest tier of each recipe's evidence in the [training report](docs/TRAINING_COMPATIBILITY.md): `capability-measured`, a held-out measure of what training changed, for MOSS-Image-SFT; `real-artifact-smoke`, a bounded run on the real model, of 1 to 200 steps, which shows the route runs and not that training converges, for Bonsai-27B-Q1, Carbon-500M, Fractale-350M, gemma-4-12B-it-fp8, gemma-4-E4B-it-bf16-GGUF, Hy-Embodied-RxBrain-1.0, Krea-2-Turbo, LiveEdit, Needle-seq2seq, Pocket-TTS, Qwen3.5-4B, Qwen3.5-9B-Q8, SenseNova-U1-8B-MoT, SimpleDiffusion-TPA-Rope, TabFM-1.0-classification, TabFM-1.0-regression, TimesFM-2.5-200M, Un-0, Unlimited-OCR, Wan2.1-T2V-1.3B. Held-out verdicts in the record `scorecard-20261226T005756Z`, published at commit `b60df57e3193`: Qwen2.5-0.5B, token accuracy 0.516 ±0.0078 against its base's 0.5 on 24 cases.
<!-- end of the training line -->

### Speed

Prompt processing (pp) is a fresh prompt's tokens over the time to its first
token, read on a model already loaded after one unmeasured prompt of that size,
so it includes each request's fixed costs; token generation (tg) is generated
tokens over decode time on a request again on the loaded model.

A picture or clip time in the second table is one whole request in a new
process, so it includes loading the model. From dropped files means the model's
files were dropped from the file cache first, so the weights are read from
disk; a time that names no start comes from an attempt that recorded none. The
time is the median of the cell's newest attempts, three at most. The last
column is the newest attempt alone; its own time can be several times the
median, and it is the time `go run ./cmd/validate -scorecard` prints where the
newest run took one attempt.

<!-- speed table: go run ./cmd/validate -readme writes it from the newest scorecard record -->
Read from the record `scorecard-20261226T005756Z`, published at commit `b60df57e3193`.

| Model | pp, about 4,096 tokens | pp, about 16,384 tokens | tg |
| --- | --- | --- | --- |
| Bonsai-27B-Q1_0 | 1,869 tok/s, 4,096 tokens in 2.19 s | 1,527 tok/s, 16,384 tokens in 10.73 s | 56 tok/s |
| Carbon-500M | 58,723 tok/s, 4,096 tokens in 0.07 s | — | 518 tok/s |
| MiniCPM5-1B | 38,577 tok/s, 4,097 tokens in 0.11 s | 18,145 tok/s, 16,385 tokens in 0.90 s | 361 tok/s |
| Qwen2.5-0.5B | 64,588 tok/s, 4,096 tokens in 0.06 s | 36,362 tok/s, 16,384 tokens in 0.45 s | 548 tok/s |
| Qwen3.5-4B | 10,118 tok/s, 4,096 tokens in 0.40 s | 5,994 tok/s, 16,384 tokens in 2.73 s | 100 tok/s |
| Qwen3.5-9B | 5,668 tok/s, 4,096 tokens in 0.72 s | 4,125 tok/s, 16,384 tokens in 3.97 s | 99 tok/s |
| Qwen3.8 Flash Next | 2,831 tok/s, 4,096 tokens in 1.45 s | 3,373 tok/s, 16,384 tokens in 4.86 s | 168 tok/s |
| Qwen3.8-27B | 1,850 tok/s, 4,096 tokens in 2.21 s | 1,523 tok/s, 16,384 tokens in 10.76 s | 50 tok/s |
| Unlimited-OCR-bf16 | 24,270 tok/s, 4,096 tokens in 0.17 s | 20,421 tok/s, 16,385 tokens in 0.80 s | 471 tok/s |
| gemma-4-12B-it | 3,061 tok/s, 4,097 tokens in 1.34 s | 2,675 tok/s, 16,385 tokens in 6.13 s | 36 tok/s |
| gemma-4-12B-it-fp8 | 3,619 tok/s, 4,097 tokens in 1.13 s | 3,089 tok/s, 16,385 tokens in 5.30 s | 49 tok/s |
| gemma-4-E4B-it | 9,492 tok/s, 4,097 tokens in 0.43 s | 7,382 tok/s, 16,385 tokens in 2.22 s | 69 tok/s |
| qwen25-05b-judged-proof | 35,440 tok/s, 4,096 tokens in 0.12 s | 24,264 tok/s, 16,384 tokens in 0.68 s | 340 tok/s |
| qwen25-05b-linux-abf3e440cf2c66e0 | 64,022 tok/s, 4,096 tokens in 0.06 s | 36,749 tok/s, 16,384 tokens in 0.45 s | 547 tok/s |
| qwen25-05b-order-25 | 33,744 tok/s, 4,096 tokens in 0.12 s | 23,539 tok/s, 16,384 tokens in 0.70 s | 341 tok/s |

| Model | time at the size a person asks for | where its newest attempt at a person's size went, after that attempt's own time |
| --- | --- | --- |
| Krea-2-Turbo | 63.8 s, median of 3 attempts from dropped files (2048 x 2048, 8 steps, flow Euler, shift 3.158) | 60.5 s: picture prompt encoded 9.2 s, picture denoised 49.0 s |
| LiveEdit | 16.4 s, median of 3 attempts from dropped files (832 x 480, 33 frames, 4 steps, chunk-causal flow) | 12.0 s: text encoder run 1.6 s, model session leased 3.4 s, source clip encoded 1.3 s, denoising pass 2.8 s, clip decoded 1.8 s |
| MOSS-Image-SFT-797fa8e678b4f | 59.9 s, median of 3 attempts from dropped files (1024 x 1024, 50 steps, flow Euler, guidance 3, shift 5) | 54.7 s: picture prompt encoded 6.4 s, picture denoised 47.6 s |
| Self-Forcing | 25.5 s (832 x 480, 81 frames, 4 steps, chunk-causal flow, guidance 1, shift 5) | 25.5 s: files beside the model named 4.8 s, model session leased 2.2 s, text encoder run 3.9 s, denoising pass 8.7 s, clip decoded 4.4 s |
| SenseNova-U1-8B-MoT-Infographic-V3 | 110.2 s, median of 3 attempts from dropped files (2048 x 2048, 50 steps, flow Euler, guidance 4.5, shift 3) | 106.3 s: model session leased 7.6 s, model.routed-image-integrate 97.7 s |
| SimpleDiffusion-TensorProductAttentionRope | 2.6 s from dropped files (256 x 256, 50 steps, Euler) | 2.6 s: model session leased 0.3 s, model.diffusion-image-integrate 2.3 s |
| Un-0 | 0.0 s, median of 2 attempts from dropped files (8 x 8, 4 steps, Kuramoto Euler) | 0.0 s: model.oscillator-image-decode 0.0 s, (no part names) 0.0 s |
| Un-0 | 0.1 s, median of 3 attempts from dropped files (16 x 16, 8 frames, 4 steps, Kuramoto Euler) | 0.0 s: model loaded 0.0 s, model.oscillator-video-decode 0.0 s, (no part names) 0.0 s |
| Wan2.1-Fun-1.3B-Camera | 111.2 s, median of 3 attempts from dropped files (832 x 480, 81 frames, 20 steps, uni_pc / simple, guidance 6, shift 8) | 107.7 s: clip denoised 92.5 s |
| Wan2.1-Fun-1.3B-Control | 195.8 s, median of 3 attempts from dropped files (960 x 544, 77 frames, 20 steps, uni_pc / simple, guidance 6, shift 5) | 191.5 s: clip denoised 166.0 s |
| Wan2.1-Fun-1.3B-InP | 119.9 s, median of 3 attempts from dropped files (480 x 768, 81 frames, 20 steps, uni_pc / simple, guidance 6, shift 5) | 116.3 s: clip denoised 101.0 s |
| Wan2.1-T2V-1.3B | 241.8 s, median of 3 attempts from dropped files (832 x 480, 81 frames, 50 steps, flow UniPC, guidance 6, shift 5) | 236.7 s: clip denoised 226.7 s |
| bookstudio | 311.6 s from dropped files (1344 x 768, 294 frames, 8 steps, two-pass ER-SDE, shift 12) | 311.6 s: pass-one condition 17.1 s, pass-one sample 84.0 s, upscale 24.5 s, refine condition 16.9 s, refine sample 105.0 s, decode 64.2 s |
<!-- end of the speed table -->

### Matched draws against stable-diffusion.cpp

FLUX.2 Klein 4B and Z-Image-Turbo are candidates that run independently of
active recipes, so neither is in the tables above. To draw Klein from the
[pinned Omarchy fileset](internal/scorecard/workflow_references.json), set
`FILESET` to its `004c5cd45fc1b6f0` directory and choose a new output directory.

```sh
go run ./cmd/evaluate -model-path "$FILESET" -render-klein 'A red cup on the table.' \
  -render-set width=1344,height=768 -seed 42 -cases 2 -media-out "$OVERGO_DATA_ROOT/experiments/klein-example"
```

That command draws pictures and times no comparison. For the comparison one
client sends Overgo's HTTP handler and stable-diffusion.cpp's `sd-server` the
same bytes of four 1024 × 1024 requests and times each from a server that
reports ready, so start-up is not compared. Overgo's handler runs inside the
client's test process and `sd-server` in its pinned container. Both read the
same files (Klein's Q8_0 weights in 4 steps, Z-Image-Turbo's int8 weights in 8,
each with a Q8_0 Qwen3-4B encoder) on the RTX 4090 D under driver 620.85.02.
The requests keep one prompt or change it at each draw; a session's first draw
loads the model and its other three are warm. Each cell is the lowest and
highest reading, Overgo's before `sd-server` `532d2c15c430`'s. From dropped
files each side ran four sessions; the other columns set four Overgo sessions
beside one `sd-server` session. Overgo drew at `ea4967506457`, and at
`ca85230aef41` from dropped files, single draw commits whose serving code is
trunk's at `2f702f7db` and `7c8df2d08`.

| Requests | First result from dropped files, ms | First result, files cached, ms | Warm, ms | Card memory, MiB | Host memory, GiB |
| --- | --- | --- | --- | --- | --- |
| Klein, one prompt | 3,147–3,322 / 3,184–3,226 | 2,523–2,567 / 2,736 | 1,295–1,345 / 1,401–1,451 | 7,662–7,851 / 11,114 | 1.5–1.6 / 2.5 |
| Klein, changing prompts | — | 2,532–2,585 / 2,792 | 1,354–1,760 / 1,396–1,472 | 10,474–10,480 / 11,114 | 1.5–1.6 / 2.4 |
| Z-Image-Turbo, one prompt | 4,473–4,632 / 4,519–4,539 | 3,680–3,773 / 3,929 | 2,163–2,184 / 2,233–2,251 | 9,372 / 13,744 | 1.2–1.4 / 1.7 |
| Z-Image-Turbo, one prompt, Overgo held to 7 GiB of card | 4,671–4,856 / 6,081–6,141 | 3,964–4,040 / 5,268 | 2,588–2,606 / 2,750–2,766 | 6,596–6,598 / 7,364 | 8.4–8.5 / 10.8 |
| Z-Image-Turbo, changing prompts | — | 3,682–3,772 / 3,927 | 2,211–2,673 / 2,248–2,284 | 13,202 / 13,744 | 1.3–1.4 / 1.7 |

Against that one `sd-server` session, every Overgo reading is better on the
first result with the files cached, on warm draws of one prompt, and on card
and host memory; so is every reading of the row that holds Overgo to 7 GiB of
card, where `sd-server` runs with `--offload-to-cpu` under no such limit and
peaks at 7,364 MiB. The readings overlap on the first result from dropped files
in the other rows, which the kept file puts down to the disk's first read and
the card's link, and on warm draws of changing prompts, where a session's first
changed prompt uploads the encoder again and is behind every `sd-server` draw
(1,739–1,760 ms for Klein, 2,649–2,673 ms for Z-Image-Turbo). The one save
timed through a desktop client, one reading a side with Overgo at `933d1f6a3`,
took Overgo 1,602 ms and `sd-server` 1,560 ms, which says nothing either way.
The two engines' pictures differ, so a judge model answered the same held-out
TIFA questions about each side's: 911 of 1,024 correct for Overgo's Klein
pictures and 910 for `sd-server`'s (164 families), 1,029 of 1,150 and 1,019 for
Z-Image-Turbo (183 families). Each pair is within the five-point margin its one
fixed look tests, and neither is a tested gain. No request failed on either
side.

`workflow_references.json` keeps every reading with the digests of its requests,
files, outputs and scores. Under "Workflow references",
`go run ./cmd/validate -scorecard` prints the readings of each measure where
every Overgo reading is at least as good as every `sd-server` one, and names the
others as still owed with the reason on record. With the retained data root,
`go test -count=1 -tags=modeltest ./cmd/evaluate -run '^(TestFlux2Klein4BReferenceAndQualityVerdict|TestZImageTurboReferenceParity)$'`
checks the file against the kept draws without a GPU draw.

### ComfyUI workflow reference parity

Overgo's time and peak device memory at the size a person asks for are compared
with an external workflow reference only where the reference stands. Each
reference in
[workflow_references.json](internal/scorecard/workflow_references.json) names
the machine it was measured on (`AI` is the reference PC under Windows 11) and
the GPU driver where its recording names one. It stands for a record of that
machine read under that driver, and judges
only readings taken under it. A time from dropped files is compared with the
reference's own time from dropped files, never its warm one. Functional
frame-floor parity is held in
[path_comparisons.json](internal/scorecard/path_comparisons.json):

<!-- workflow-parity: go run ./cmd/validate -readme writes it from the newest scorecard record and internal/scorecard/workflow_references.json -->
Overgo's columns are read from the record `scorecard-20261226T005756Z`, published at commit `b60df57e3193`; each reference's columns are its own measurement.

| Model | Workflow | Reference | Measured on | Overgo time | Reference warm time | Overgo peak memory | Reference peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wan2.1-T2V-1.3B | `t2v-81f` | ComfyUI 0.46.0 | AI (windows/amd64) | — | 229.2 s | — | 12.6 GiB |
| Wan2.1-Fun-1.3B-InP | `inp-published` | ComfyUI 0.46.0 | AI (windows/amd64) | — | 103.5 s | — | 13.7 GiB |
| Wan2.1-Fun-1.3B-Control | `control-published` | ComfyUI 0.46.0 | AI (windows/amd64) | — | 169.8 s | — | 14.7 GiB |
| Wan2.1-Fun-1.3B-Camera | `camera-zoom-in` | ComfyUI 0.46.0 | AI (windows/amd64) | — | 93.2 s | — | 13.8 GiB |
| Wan2.1-T2V-1.3B | `t2v-81f` | ComfyUI 0.46.0 | linux (linux/amd64) under driver 615.78.08 | — | 224.6 s | — | 12.0 GiB |
| Wan2.1-Fun-1.3B-InP | `inp-published` | ComfyUI 0.46.0 | linux (linux/amd64) under driver 615.78.08 | — | 109.8 s | — | 13.5 GiB |
| Wan2.1-Fun-1.3B-Control | `control-published` | ComfyUI 0.46.0 | linux (linux/amd64) under driver 615.78.08 | — | 179.5 s | — | 14.4 GiB |
| Wan2.1-Fun-1.3B-Camera | `camera-zoom-in` | ComfyUI 0.46.0 | linux (linux/amd64) under driver 615.78.08 | — | 98.5 s | — | 14.2 GiB |

Workflow references:
- Wan2.1-T2V-1.3B video-gen: no reference stands on linux (linux/amd64), so none of its readings is compared with one; ComfyUI 0.46.0's (t2v-81f) was measured on AI (windows/amd64).
- Wan2.1-Fun-1.3B-InP video-gen: no reference stands on linux (linux/amd64), so none of its readings is compared with one; ComfyUI 0.46.0's (inp-published) was measured on AI (windows/amd64).
- Wan2.1-Fun-1.3B-Control video-gen: no reference stands on linux (linux/amd64), so none of its readings is compared with one; ComfyUI 0.46.0's (control-published) was measured on AI (windows/amd64).
- Wan2.1-Fun-1.3B-Camera video-gen: no reference stands on linux (linux/amd64), so none of its readings is compared with one; ComfyUI 0.46.0's (camera-zoom-in) was measured on AI (windows/amd64).
- Wan2.1-T2V-1.3B video-gen: no reference stands on linux (linux/amd64), so none of its readings is compared with one; ComfyUI 0.46.0's (t2v-81f) was measured on linux (linux/amd64) under driver 615.78.08.
- Wan2.1-Fun-1.3B-InP video-gen: no reference stands on linux (linux/amd64), so none of its readings is compared with one; ComfyUI 0.46.0's (inp-published) was measured on linux (linux/amd64) under driver 615.78.08.
- Wan2.1-Fun-1.3B-Control video-gen: no reference stands on linux (linux/amd64), so none of its readings is compared with one; ComfyUI 0.46.0's (control-published) was measured on linux (linux/amd64) under driver 615.78.08.
- Wan2.1-Fun-1.3B-Camera video-gen: no reference stands on linux (linux/amd64), so none of its readings is compared with one; ComfyUI 0.46.0's (camera-zoom-in) was measured on linux (linux/amd64) under driver 615.78.08.
<!-- end of the workflow-parity -->

### Sample outputs

Each sample is named by the SHA-256 of its bytes, so it is checkable against
the run that produced it. A timing request is an output of the attempts the
scorecard reads, exported from the store into [assets](assets) by
`go run ./cmd/validate -export-samples -media-scope measured`; its
time and memory are in `go run ./cmd/validate -scorecard`. A sample
drawn at its developer's recommended settings says so, with its whole request,
and was drawn by `go run ./cmd/recipe run -fresh` on the date and commit it
names, in the time it gives.

**Krea-2-Turbo, text → image.** "a red fox licking a vanilla ice cream cone in
snow", 512 × 512, 4 steps, seed 2026.

![Krea-2-Turbo: a red fox licking a vanilla ice cream cone in snow](assets/4f08c0fe12295fba0593c4932420b9d49defe20ce73a00b3b59c223f4f1840c3.png)

**MOSS-Image-SFT, text → image.** "A small red sailboat on a quiet lake at
sunrise.", 1024 × 1024, 50 steps, guidance 3, seed 42.

![MOSS-Image-SFT: a small red sailboat on a quiet lake at sunrise](assets/cfab6e10e0551187ce87aec12beab4f438ad063b2b202def0d6e8bf5856903d8.png)

**SenseNova-U1-8B-MoT-Infographic-V3, text → image.** At the model card's
settings for infographics: 'An infographic titled "How Solar Power Reaches
Your Home": four numbered steps left to right, each a flat icon with a short
label: 1 Sunlight hits the solar panels, 2 Cells turn light into DC
electricity, 3 An inverter changes DC to AC, 4 Power flows to the home and the
grid. Below, three key facts in rounded boxes: "Panels last 25+ years", "Zero
emissions while running", "Excess power goes back to the grid". Clean layout,
blue and orange palette, white background.', 2048 × 2048, 50 steps, guidance
4.0, timestep shift 3.0, seed 2026, drawn on Windows 11 on 2026-11-24 at
7c6bef92f through `go run ./cmd/recipe run -fresh` in 2 min 34 s. The scorecard's timing
request is "a minimal infographic of three rising bars labeled A B C" at
512 × 512 in 4 steps, guidance 4.5, seed 2026
([picture](assets/2ff397c2af4142c28e0de7b09e510422e2bcd6a09731f3659d76055bb8d3e9fd.png)).
A 1536 × 2720 infographic in 50 steps from the frozen visual-review case:
[image](assets/5f3a56dff6b7a4a9e96d3d129082fdc349717357ff48d54454ff9535fb0cce68.png).

![SenseNova at the model card's settings: an infographic of how solar power reaches a home, in four steps and three key facts](assets/ac21787ff98492136241698989230c5af3ba2f27b5d63175d3db144cab757b4d.png)

**SimpleDiffusion-TensorProductAttentionRope, noise → image.** At its author's
settings, as the training script's sample() draws them, sixteen 256 × 256
pictures at once in 50 steps, `{"seed": 2026, "steps": 50, "height": 256,
"width": 256, "batch": 16, "sheet": true}`, laid out four to a row as the
author saves them, drawn on Windows 11 on 2026-11-12 at 1ad2eb382 with this sample's change
in 37 s. Each agrees with the author's sampler from the same noise at 49 to
53 dB. The model mixes the pictures of a batch in its transformer blocks and
was trained on batches of 16 to 128, so a picture drawn alone comes out pale
and noisy. The author's saved sheets look darker because its script writes the
model's -1 to 1 range straight to a picture that clips below 0; this sheet maps
the range as the model was trained. The scorecard's timing request is one
picture drawn alone in 8 steps at seed 2026
([picture](assets/cd3f5feb951d9413f07060683035b12baaa909f67dead4b698c0fac24a629220.png)).

![SimpleDiffusion at its author's settings: sixteen 256 by 256 pixel-art characters in 50 steps](assets/e4efeb2e0744419f7e2102d60f62eeb6a107be5b2e14445e78dd9d19e584c6a1.png)

**Wan 2.1 1.3B workflows (Linux, 2026-12-06 at `948e194a4`).** All four official
Wan 2.1 1.3B workflows below were recorded during the Linux scorecard run on
Ryzen 9 9950X + NVIDIA RTX 4090 D 48 GiB (`scorecard-20261206T210651Z`, preview
GIFs encoded from each run's full-resolution output):

- **Wan2.1-T2V-1.3B (`t2v-81f`, text → video):** 81 frames at 832 × 480, 50
  steps, flow UniPC, guidance 6, shift 5 — **244.4 s, 9.58 GiB peak**
  (`evidence:sha256:6c3c4a878c4dd2c9bd7bad3f2e18b43ada486f43c075f10d14de0ac4bf3736a9`).

![Wan2.1-T2V-1.3B Linux 948e194a4: red fox on a snowy pine forest trail, 81 frames at 832 by 480](assets/c043a90c6bfac46b87d50dc5919bbf56d8ef61a1fd6e0636a6d4dbff12d15987.gif)

- **Wan2.1-Fun-1.3B-InP (`inp-published`, start/end picture + text → video):**
  81 frames at 480 × 768, 20 steps, UniPC simple, guidance 6, shift 5 —
  **120.7 s, 12.71 GiB peak**
  (`evidence:sha256:c7436f785f6b67736694339933135d44bf877c1d51151b3714ce7ae5433073fb`).

![Wan2.1-Fun-1.3B-InP Linux 948e194a4: red sailboat gliding across a misty sunlit lake at sunrise, 81 frames at 480 by 768](assets/f7f05d516fbc3cf4c057c2c9929846dac6e5d862cca40a095863164044fb8bb8.gif)

- **Wan2.1-Fun-1.3B-Control (`control-published`, video + text → video,
  Depth Anything V2 guided redraw):** 77 frames at 960 × 544, 20 steps, UniPC
  simple, guidance 6, shift 5 — **198.5 s, 15.27 GiB peak**
  (`evidence:sha256:76be9b8c7cc35cf2d2f39c7baa45e4c0fc7d95766a089373cea71b6346a90d6f`).

![Wan2.1-Fun-1.3B-Control Linux 948e194a4: depth-guided redraw of a golden retriever running on a beach at sunset, 77 frames at 960 by 544](assets/c291adce379ecf04beccb9095839c093eb553690cc104c60feaf23dcfc190501.gif)

- **Wan2.1-Fun-1.3B-Camera (`camera-zoom-in`, image + camera move + text →
  video):** 81 frames at 832 × 480, 20 steps, UniPC simple, guidance 6, shift 8
  — **112.4 s, 13.38 GiB peak**
  (`evidence:sha256:f37aa9ebf83b6f01ec647c639c49d2907aff07d3df182a948499c24a12bc632c`).

![Wan2.1-Fun-1.3B-Camera Linux 948e194a4: Zoom In camera trajectory over the red sailboat at sunrise, 81 frames at 832 by 480](assets/36b082fcf5bf072b83079d2686d7bbabf0d5aa2fe7f60cfe8f80d1dbe7b09599.gif)

**Earlier Wan 2.1 1.3B and LiveEdit showcase clips (Windows 11, 2026-11-24 to 2026-12-02).**
Drawn on Windows 11 on the same RTX 4090 D PC before the Linux move:

**Wan2.1-T2V 1.3B, text → video.** At the model card's settings (its
`model-card` preset): "A golden retriever runs along a beach at sunset,
splashing through shallow waves, sea spray glittering in the warm light, the
camera tracking alongside it.", 81 frames at 832 × 480, 50 steps, guidance 6,
shift 8, seed 2026, drawn on Windows 11 on 2026-11-24 at 7c6bef92f through
`go run ./cmd/recipe run -fresh` in 6 min 11 s.

![Wan2.1-T2V at the model card's settings: a golden retriever runs through the shallow waves of a beach at sunset, 81 frames at 832 by 480](assets/736dfd8a379b5bf70111bad8ab7ed45dc03ddb0ced6aa92cfaa2adb40da1e536.gif)

**Wan2.1-Fun-1.3B-InP, start picture + text → video.** Made from the
MOSS-Image-SFT sailboat picture above (`output:sha256:cfab6e10...`) under the
official `wan-fun-inp` preset: "A small red sailboat glides across a quiet
sunlit lake at sunrise, gentle ripples on the water.", 81 frames at 480 × 768,
20 steps, UniPC simple, guidance 6, shift 5, seed 2026, drawn on Windows 11 on
2026-12-02 at cc361cff3 through `go run ./cmd/recipe run -fresh` in 3 min 31 s.

![Wan2.1-Fun-1.3B-InP: the MOSS-Image-SFT red sailboat picture animated across a quiet sunlit lake at sunrise, 81 frames at 480 by 768](assets/2aa1710206dcd97ceec27139f74de07ea9f57972d659e648c73c0dac06175d2e.gif)

**Wan2.1-Fun-1.3B-Control, video + text → video (depth-guided redraw).** A
redraw of the `Wan2.1-Fun-1.3B-InP` clip above guided by Depth Anything V2
Small under the official `wan-fun-control` preset: "An oil painting of a small
red sailboat gliding across a calm lake at sunrise, warm golden brushstrokes
and shimmering reflections on the water.", 77 frames at 480 × 768, 20 steps,
UniPC simple, guidance 6, shift 5, seed 2026, drawn on Windows 11 on 2026-12-02
at cc361cff3 through `go run ./cmd/recipe run -fresh` in 3 min 19 s.

![Wan2.1-Fun-1.3B-Control: depth-guided oil-painting redraw of the sailboat clip above, 77 frames at 480 by 768](assets/c0713a206c3d743e0b7a8864d4a0d36ec8fb7a6df8d1d9a20aa9d089b4c514f8.gif)

**LiveEdit edit of the sailboat clip, video + instruction → video.** The
`Wan2.1-Fun-1.3B-InP` clip above edited with the instruction "Change the red
sailboat to a bright blue sailboat.": 4 steps of chunk-causal flow at 832 × 480,
seed 7, drawn on Windows 11 on 2026-12-02 at cc361cff3 through
`go run ./cmd/recipe run -fresh` in 54 s.

![LiveEdit edit of the Wan2.1-Fun-1.3B-InP sailboat clip: red sailboat recolored toward blue](assets/faebe0ff52bf72a73339568f1900b39397449542aee555d9eb858a378671c777.gif)

**Wan2.1-Fun-1.3B-Camera, image + camera move + text → video.** Made from the
same MOSS-Image-SFT sailboat picture with camera move `Zoom In` under the
official `wan-fun-camera` preset: "A small red sailboat on a quiet lake at
sunrise, gentle ripples on the water.", 81 frames at 832 × 480, 20 steps, UniPC
simple, guidance 6, shift 8, seed 2026, drawn on Windows 11 on 2026-12-02 at
cc361cff3 through `go run ./cmd/recipe run -fresh` in 2 min 52 s.

![Wan2.1-Fun-1.3B-Camera: Zoom In camera trajectory over the MOSS-Image-SFT red sailboat picture, 81 frames at 832 by 480](assets/2325bb1bee39a984a41f8d1338a998a6a768bfce01795110d97548acbc1b3a6f.gif)

**Self-Forcing (Wan2.1-T2V 1.3B, distilled), text → video.** At its
developers' settings, with Wan's own model-card example prompt, "Two
anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on
a spotlighted stage.", and seed 2026: 81 frames at 832 × 480, 4 steps, chunk-causal flow, guidance 1,
shift 5, seed 2026, drawn on Windows 11 on 2026-11-13 at eb197def6 in 36 s.

![Self-Forcing at its developers' settings: two cats in boxing gear fight on a spotlighted stage, 81 frames at 832 by 480 in 4 steps](assets/ac25d26eaddd2097b828047aafe04ffebd87231fb87532faf36734d9ee2ef519.gif)

**LiveEdit, video + instruction → video.** The first 33 frames of the Wan clip
above, at 832 × 480, the size the editor was trained at, with the instruction
"Change the dark blue collar to a red collar.": four denoising steps of
chunk-causal flow, seed 7, drawn on Windows 11 on 2026-11-25 at c21345fd7 in
25 s. The source
is on the left and the edit on the right. The editor makes the change and more:
the collar turns red and a red coat comes with it, as the model's own code does
when told to recolour one thing (TestServedEditMatchesTheModelsOwnEdit). Told
instead to make it snow, to make it night or to turn it into a cartoon, it gave
the clip back nearly as it was.

![LiveEdit at its own size: on the left a golden retriever runs through the surf at sunset; on the right the same clip after "Change the dark blue collar to a red collar.", the dog in a red collar and a red coat](assets/5d486644e2fe4e5c2a53a1337e6c5579ed63ba0422a24652d0ab36163168f1ec.gif)

**MiniMax H3 (BookStudio), text → video clip.** "A woman of 34 with short dark
hair, in a long green wool coat, stands on a wooden jetty over a calm grey
river in evening fog. Water against wood." With seed 42, H3 rendered a silent
22-frame shot at 1344 × 768 and 24 fps in 63.6 s. The strip shows frames
0, 11 and 21.

![Three frames of a woman in a green coat on a wooden jetty by a misty river](assets/f4d22d012a87e9613c9e1331a0c817a49462420d2b16f91310d5f2905ca77714.png)

**Drama 3 (4 bpw, K256), text → speech.** "Good evening. This is the harbour
office." With seed 0 and no reference voice, Drama 3 generated
[3.39 s of mono speech at 44.1 kHz (WAV)](assets/f39b992691fe2930bc330d75b833eb3668756713b0dfabfa154ce1692bfd9f0b.wav) in 6.38 s.

**pocket-tts, text → speech.** "Once upon a time, in a quiet valley, a small
fox learned to sing.", voice alba: 5.4 s of 24 kHz audio in 2.6 s on the host
(Windows 11;
[WAV](assets/e845e24c17cae1270136a1aac2feb680c79e81c842a243ef2e69def47db8bc4a.wav)).

**granite-speech 470M and nemotron, speech → text.** The same held-out
LibriSpeech clip (transcripts from the Windows 11 sample run).
granite: "my 1st and principal reason was
that they enforced beyond all resistance on any student who might attempt to
copy them this method of laying portions of distinct hue side by side".
nemotron: "My first and principal reason was that they
enforced beyond all resistance on any student who might attempt to copy them
this method of laying portions of distinct hue side by side."

**Hy-Embodied-RxBrain-1.0, image + question → answer.** On the model's own
demonstration picture, "What objects are on the stovetop, and where is the
green toy?" → "The stovetop holds a metal pot on the left burner", the
request's 12-token budget.

**Un-0, class → picture or clip.** A 120 kB toy model of 8 × 8 pictures:
its three classes (a row each) by seeds 1 to 8 (a column each), each picture
drawn on Windows 11 through `go run ./cmd/recipe run -fresh` on 2026-11-24 at
7c6bef92f and scaled 16 times by whole pixels into one card, so each of its
pixels stays square.

![Un-0: its three classes by seeds 1 to 8, each 8 × 8 picture scaled 16 times](assets/1a7f4dd35638d70cb0545fdad266d557c4de21e19c6fc995a70ab3a6a4949686.png)

## Training

One Muon optimizer handles matrices, vectors, scalars, embeddings,
normalization parameters, and adapters. The recipe binds the
[optimizer policy](internal/trainingprogram/optimizer_policy.json); the count
$P$ of parameters in the run's plan, a frozen embedding table among them,
determines its settings:

- **Learning rate:** $\eta=P^{-0.6}$, constant, for a model that already
  learned; $P^{-0.5}$, decaying linearly, for weights trained from
  initialization.
- **Momentum:** $\mu=(N-1)/(N+1)=29/31$ with $N=30$ effective samples, from the
  rule of thumb of Cochran's confidence-interval criterion.
- **Update scale:** $\eta\sqrt{\max(m,n)}\sqrt{1-\mu^2}$ per $m\times n$ group.

Muon combines gradients with momentum, normalizes the Nesterov direction, and
orthogonalizes by Newton–Schulz iteration. On CUDA a resident trainer's math
stays on the device and only scalars cross to the host, and a flat or streamed
step copies its weights to the device and back. Optimizer state keeps the resolved
settings, update count, and momentum. Suitability is assessed per task through
training evidence.

Use `cmd/train` with a registered recipe, `-objective <alias>` for a training
split with a held-out verdict, or `-route <trainer>` for a bounded family
trainer. A training recipe activates when its first successful run verifies it.

Fresh and resumed runs automatically compare selected inputs with the run's
own held-out split, committed OvergoDB benchmark imports (including direct
imports outside the active catalog), and files under `datasets/held-out/` and
`datasets/heldout/` in the data root. Local data needs no permission file.
The check covers file bytes, text and JSON questions, conversations, decoded
PNG and JPEG images, and decoded WAV audio. A `.bin` file is compared by
bytes alone. Unsupported held-out formats and unreadable references stop
the run.

Registered sources must match their current aliases and pinned inventories.
Publisher canaries, explicit training prohibitions and evaluation-only
restrictions still block use. Existing `training-use.json` declarations
beside the store can add restrictions and exclusions. They cannot override
a match or a prohibition. Each checkpoint records the checked reference
identities, selected inputs and reads, including the prior checkpoint on
resume. Use `go run ./cmd/overgodb query -dataset-audit` to check the
catalog against disk.

See the [optimizer](internal/hostoptimizer/optimizer.go) and
[training compatibility](docs/TRAINING_COMPATIBILITY.md) for implementation and
recorded runs.

## Media Studio

Open **Create → Media Studio**, or choose **Open in Media Studio** on a saved
picture, clip or recording. Opening an artifact previews it without creating
a project. Available actions depend on the recipes registered on the server.

| Workspace | What you can do |
| --- | --- |
| Image | Generate variations, apply a project look, edit a selected region or use a picture as a presenter. |
| Video | Generate clips, compare takes and extend a shot. For native continuation, open the original take with its saved motion state. |
| Music | [Generate a track](#generate-stereo-audio), listen to saved takes and mix one into a project or a BookStudio scene. |
| Lip sync | Pair a portrait with an audio track, preview a phrase, assign speakers and direct cutaways on the waveform. |
| BookStudio | Start with a book, script or idea. Edit the cast and shots, review takes and export a clip, chapter or complete production. |

In **Music**, choose **Use this track** after generation or open a saved
WAV in Media Studio and choose **Use as music**. Pick a destination,
adjust **Music level** and choose **Add music**. The track plays once from
the project or scene start. A scene track plays alongside project music.
Each has its own level. Undo restores the previous mix without regenerating
the audio. To drive a performance instead, choose **Open as recording**.

Lip sync accepts narration, dialogue, music and mixed recordings. An optional
aligned voice guide drives the performance while the original mix stays in
the export. Preview a phrase and the silence on both sides before rendering
a long track. Check singing separately from speech.

To adjust framing, choose **Crop portrait** on an uploaded or saved
portrait. Drag around the face and shoulders or enter the left edge,
top edge, width and height in pixels. **Use full portrait** cancels
the crop. **Save presenter** stores the selection as a separate PNG
without running the model. Undo restores the previous presenter.

If a recording has one microphone per channel, open **Presenter guides**.
Choose the presenter, select their channel under **Guide source**, then
choose **Save guide**. For a stereo interview, assign left and right to
the two speakers. The channel must be present throughout the recording.
Voices mixed on one channel stay together. You can still upload a
separate guide for any speaker. Only the original mix plays in the export.

If the voice is on one side and the backing is identical on both,
choose **Stereo difference** under **Guide source**. It halves the
difference between left and right to leave room for loud peaks.
Any voice shared by both channels also cancels. Use **Listen to guide**
to check the beginning, middle and end of a line, especially where
voices overlap. Even with clean pauses at both ends, the guide can
switch to another speaker midway through a line. If that happens,
choose a channel that carries the presenter throughout or upload an
aligned, isolated track.

When the same backing plays at different levels on the two sides,
select a passage where the presenter is silent and the backing is audible.
Choose **Match background from selection** and **Save guide**. Studio
checks the balance across both halves of the selection, then applies it
to the whole guide. Listen again near the end. Moving sounds can leak
through, and a voice with the same balance as the backing can disappear.

With a newly imported guide, use **Waveform source** to see the speech
stem or a presenter's voice against the same timeline. The stem includes
your timing offset. Switching the display keeps the zoom and selection
and leaves the original mix playing.

For a pause, select the speaker's range and open **Listener and cues**.
Move the timeline playhead to the start of the pause and choose **Add pause
cue**. Adjust the end time and expression, then **Save performance**. This
only directs the picture. Select an interval within that speaker's range,
choose **Use for preview** and audition it with the same presenter to see
the timed cues and silent listener.

If the presenter starts speaking during a pause, try **Neutral camera
prompt** in the same controls or on an accepted script line. It asks the
presenter to look at the camera and leaves speech timing to the audio.
In one short H3 portrait test this kept the lips closed during silence,
but the camera moved closer. In an eight-second whisper test, delaying
the recording by 30 frames shifted the mouth movements by 29 frames.
The mouth still opened half a second before the recording started.
Preview the first words and the framing before using it on a longer passage.

For a quiet opening, start the first speaker’s range at the first word.
Preview the opening frame before approving the take. Lip sync holds
that frame over the lead-in, including in the exported MP4. This keeps
the original audio and avoids animating the pause. If the first frame
already shows an open mouth, use a cutaway instead.

In two H3 tests with the same portrait, a short spoken line and an
eight-second whisper, this edit kept the lips closed for all 30 opening
frames. The speech timing was within one frame of the intended delay.
Check the whole picture too. The short take showed an unexpected hand
even when the gesture cue asked for hands to stay below the frame.

For a completely still face, assign the gap to **Hold picture**, then
choose **Edit cutaway**. Pick a saved portrait with closed lips in
**Cutaway source**, leave **Presenter width** at zero and choose **Place
picture**. The gap plays the original audio without generating another
take. A later hold repeats the previous frame, even if the mouth
was open.

To keep the same framing during a pause, set **In** and **Out** on the
timeline, pause on a closed-mouth frame of the original take and choose
**Hold current frame**. The frame can come from outside the marked range.
Studio saves the frame as a still and places it over the selection. The
audio keeps playing and the take resumes at the end of the selection.
Use **Restore original picture** to remove the insert.

For a precise hold, set **Snap to** to **Frame**. Focus **Scrub timeline**
and use the left and right arrow keys to move one frame at a time within
the shot. **Set out** includes the frame you see, so setting both marks
on the same frame selects one picture. Step across both ends of the hold.
Choose a closed-mouth frame that matches the head position just before
and just after the selection. In a 16-second whisper test, repeating the
previous frame removed four early mouth openings but left a jump when
motion resumed. An earlier frame reduced the largest jump across the two cuts.

To keep a blink or head movement, hold just the mouth. On a closed-mouth
frame, draw a **Box** around the lips with a little space on each side.
End the selection before speech resumes. Move the box at keyframes as the
face moves. Under **Person**, choose **Hold tracked region** and **Preview
alternate**. The first visible box supplies the pixels. Hidden frames and
protected areas keep the original footage. Check the edges and the return
to speech before accepting. The edit keeps the audio and runs no model.

On one generated portrait at 24 fps, we rendered the same phrase twice
with H3, then repeated both takes with a closed-lips cue during silence.
With the phrase delayed by 30 frames, the cue reduced visible mouth
opening during the pause from 22 frames to 10. Both takes closed on
frame 39. With speech first, both mouths stayed closed over the last
28 frames on visual review. The prompt can help but cannot enforce timing.

### Edit part of an image

Open **Canvas → Edit image** and mark the area you want to change.
Draw a mask or choose **Import mask** for a PNG. With a depth model
available, choose **Depth**, drag a line across the subject and adjust
**Far depth** and **Near depth**. Turn on **Show protected area** to
check which parts of the picture will stay untouched, then choose
**Save selection**.

Start with **Detail** at 1 to give the editor the whole picture. For a
small object, try 2 to focus on a smaller window around the mask.
Compare the edges at **Actual pixels**. A tighter crop can change how
light and colour meet the surrounding image. With **Repaint**, lower
**Repaint strength** to keep more of the original.

Set **Candidates** above 1 and choose **Preview alternate** to try
consecutive seeds. Studio renders one at a time. **Cancel preview**
keeps completed candidates. Choose a tile to compare with the original,
then select **Use as project image** to save your choice.

### Image enhancement

Open **Finish image** on an imported picture, a generated result or a PNG
or JPEG in Gallery. **Finish images** can process the current page or
result set one image at a time. Cancel to stop the batch and keep the
completed pictures. Compare at **Actual pixels**, export a PNG or open
the result in Media Studio. Each finish saves the source and settings
with the result. It leaves the project image unchanged.

On the project image, choose **Canvas → Edit image → Upscale · Lanczos**.
Pick 2×, 3× or 4×, then **Preview alternate**. Use **Actual pixels** to
inspect edges before choosing **Use as project image**. Lanczos preserves
transparency and needs no model, prompt or mask. The original stays in
**Image version**. **Upscale · Generative redraw** is available when an
image editor has a larger canvas and may change fine details.

After accepting an enhancement, choose **Refine enhanced image** for an
optional second pass. This requires a reference editor that matches the
enhanced dimensions exactly. Describe the change, then compare it with the
first pass before saving. Use the approved version as a character picture
or opening frame without running the editor again.

For an opaque image, **Clean up or upscale · NVIDIA RTX** runs NVIDIA Video
Effects on a single frame. Choose **Original** with noise reduction or deblur
to keep the size, or enlarge by 2×, 3× or 4×. Choose a **Clean** level for
clean sources or **Compressed** for compression artifacts. **Sharpen after
effects** is optional. Preview at actual pixels before saving a version.
If RTX is unavailable or the image has transparency, use Lanczos.

For an opaque image, **Enhance or upscale · Kandinsky ImageSR** adds
detail at the original size, 2× or 4×. Start with **Creativity 4**.
Lower it toward 0 for a lighter touch or raise it toward 8 for more
detail. Check faces and lettering at actual size. The model can invent
details. Previewing leaves the original intact.

Install the [ImageSR 2.0 Q8_0 release](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/tree/0bbbd2f4d6bdd2bb80b8c5151a0a95ab7b05023c)
in `$OVERGO_DATA_ROOT/models/Kandinsky-ImageSR-2.0-GGUF`. Keep the
original x1 GGUF, model index, transformer configuration and FLUX VAE
together. All three scales use the same weights. Gallery can keep one
matching ImageSR configuration in memory between pictures. It releases
the cached model when another task needs the space.

### Video enhancement

In **Media Studio → Video** or **Generation**, open **Video enhancement** on
a supported video recipe. **Original** leaves the frames unchanged. Try
**Clean up** for light noise and blur reduction, **Restore footage** for a
stronger pass or **Enhance 2×** to double both dimensions. Adjust the settings
independently and check the output dimensions before generating.

NVIDIA Video Effects runs noise reduction and deblurring at strengths 1–4
before optional 2×, 3× or 4× upscaling. Choose **Clean** for clean sources
or **Compressed** to suppress compression artifacts. **Auto** uses the
machine's measured upscale level when available. This step runs during clip
generation and is separate from H3 refinement.

For H3, choose **Draft** and set both refinement dimensions equal to
the first pass to save a native-size clip. Increase both for a resized
preview. Choose **Final** for a second pass or to continue the shot.

For a face close-up, compare a native-size draft with **Final** before
choosing a smaller draft for speed. On two 56-frame H3 portrait clips,
both blinded AI reviews favored the native and refined takes over the
enlarged drafts for facial resemblance and texture. The smaller draft
was faster. These timings include generation and final AVC encoding at
512×640 and 24 fps on an RTX 4090 D. The second draw used a new seed.

| H3 delivery | First draw | Second draw |
| --- | ---: | ---: |
| Native 512×640 draft | 40.43 s | 18.04 s |
| 256×320 refined to 512×640 | 43.29 s | 22.71 s |
| 256×320 with RTX Clean High 2× | 31.45 s | 11.71 s |
| 256×320 with Lanczos 2× (comparison only) | 30.67 s | 11.50 s |

Every export preserved the encoded audio and decoded samples. No path
won on time, memory and all five review criteria across both draws.
The comparison covers one portrait and one recording.

For an existing MP4, open **Finish clip · RTX, Kandinsky VSR or stereo** in Gallery, on a
generated result or beside a Media Studio take or imported video. Choose an
effect and **Preview range** to compare the selected frames side by side
without sound. Frame numbering starts at zero. **Export full MP4** saves a
separate copy with the original audio and subtitles. The original take
remains available for continuation. Repeating the same export reuses it.
Use unrotated, square-pixel SDR footage with a constant whole-number frame
rate. For BookStudio takes tagged with the sRGB transfer curve and
BT.709 primaries and matrix, the finisher converts decoded RGB to BT.709
before estimating depth or applying effects. HDR is unsupported.
The saved file limit is 64 MiB. Previews and stereo exports use H.264.
Other full exports use HEVC where NVENC is available and H.264 otherwise.

**Stereo · depth shift** estimates a second view using Depth Anything V2
Small on CUDA. Choose full side by side for twice the width, half side by
side to keep the original dimensions, or red/cyan for anaglyph glasses.
Set the maximum shift in source pixels (default 32) and the convergence
plane from 0 (far) to 1 (near). A preview scans the entire clip so its
depth range matches the export. The effect fills gaps by extending nearby
pixels. At 32 pixels this left streaks around hair and clothing in a
BookStudio test shot. Reduce the shift if edges stretch. Depth can flicker between frames.
At a 32-pixel maximum shift, 5,824 of 193,536 overlapping eight-pixel
cells (3.01%) changed displacement even after aligning 49 crops from one
still. Across 25 moving takes the rate was 6.37%, which also includes
real motion. These measurements use 512×512 windows and do not establish
stereo viewing comfort. Use this effect separately from RTX and Kandinsky.
Install the weights at
`$OVERGO_DATA_ROOT/models/depth-anything-v2-small/depth_anything_v2_vits.pth`.

**Kandinsky VSR** is experimental. Use 24 fps at 256×256 for 2× or 2.25×,
or 128×128 for 4×. The model may invent details. Enter the first frame of
each new shot in **New shots** (for example, `48, 120`) to prevent blending
across cuts. An empty field treats the clip as one shot. Overgo runs two
denoising steps per tile in five-frame windows, averages their shared
frame and discards tail padding. Preview uses the same windows as export.
Install the [two-step Q8_0 release](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF/tree/5932d05392420b67c1dac144d74212c442f0079e)
in `$OVERGO_DATA_ROOT/models/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF`
with its VAE, latent upscaler and configuration files. This path uses
CUDA independently of the RTX Video Effects libraries.

Preview before using VSR on a full take. On eight held-out 25-frame
clips at 24 fps, restored from 256×256 to 512×512, two-step VSR scored
lower on VMAF and increased frame-to-frame error on every clip compared with
Lanczos. Mean VMAF was 31.35 for VSR, 81.00 for Lanczos and 83.37 for
RTX Clean High. RTX increased frame-to-frame error on seven clips.
On an RTX 4090 D, the first preview averaged 20.20 seconds for VSR,
0.70 for Lanczos and 0.96 for RTX. These measurements cover saved
clips at 2× only. They exclude generation and full export.

In BookStudio, expand **Review and Output → Finish approved takes**.
Choose a project finish and override individual shots, or keep the project
on **Original take** and finish just one shot. Effects run on the approved
picture before it is fitted to the delivery resolution. They leave the
original soundtrack, cuts, captions, titles and inserts intact. Use VSR
only for single-shot 256×256 takes at 24 fps.

Render a selection with sound before exporting a chapter or the complete
production. The first size estimate shows uncompressed video. After a
render at the same resolution and quality, Studio estimates the MP4 from
its measured size and duration. Allow extra space for cached takes and
chapters. Resume reuses finished takes, including after a stop.

### Making a film

BookStudio can use a chat model to write a script, image models to draw the
cast and locations, speech models to record dialogue and MiniMax H3 to render
shots. FFmpeg assembles the film and subtitles. Review each stage and rerun
only the work affected by an edit. The `bookstudio` timing in the scorecard
measures a single H3 shot.

When you start from a book, the writer asks for a structured answer with
thinking disabled and uses the context left after the prompt. Explicit
server limits still apply. BookStudio retries cut-off replies and reports
an error if it runs out of attempts without a usable answer. Choose
**Stop** to cancel the current run.

BookStudio saves the complete paragraphs and dialogue in `script.raw`
before planning shots. The raw script has no word-count target. The
writer uses cast aliases such as “the young pilot” to identify speakers
across split lines. In dialogue-only shots it keeps delivery cues such as
“softly” and removes unsupported gestures from the plan. When consecutive
dialogue paragraphs give the same speaker,
it rereads the disputed lines with the book’s explicit attributions and
the surrounding prose. A speaker can still take consecutive turns.
If a shot has no lighting to inherit, the writer must specify the light
or darkness. If layout fails, resume from the saved raw script.

Use `until=script` to review the raw script and shot layout. Automatic
layout respects prose paragraph breaks and can divide a long speech
across clips without shortening it. When a character wakes or goes outside
within an unspoken paragraph, the planner can give each setting its own
shot while keeping the raw paragraph intact. Use `until=words` to write detailed
actions and narration. Both stop before making pictures or sound.

H3 uses the selected reference pictures for appearance and voice samples
for speaker identity. The generated shot prompt specifies the action,
dialogue, camera and current lighting. A location drawn in daylight can
serve a night scene without repeating the daylight description.

Dialogue review starts when BookStudio saves the raw script. It lists
quotations marked as unspoken and flags the first difference in wording,
order, chapter or explicitly named speaker it finds against the book.
During writing it checks the lines already written and the planned lines
for unfinished shots. These warnings leave the script unchanged.

Before rendering, check the cast and action against the passage. Review
speaker changes especially closely when the prose leaves the speaker
unnamed. A complete reply can still give a line to the wrong character.

The BookStudio workspace,
[cmd/bookstudio](cmd/bookstudio/main.go) and, for agents, the MCP endpoint
`/bookstudio/mcp` do the same [operations](internal/bookstudio/operations.go).

```powershell
go run ./cmd/bookstudio create title=Crossing book=@crossing.txt models=@models.json
go run ./cmd/bookstudio make film=crossing
go run ./cmd/bookstudio save film=crossing part=film to=crossing.mp4
```

### Experimental control vectors

On a compatible local text model with a repository, open **Control vector**
in **Chat → Settings → Conversation** or below the Media Studio workspace
selector. Pick a saved map or create one from two contrasting examples.
Choose a mode and strength, then check **Enable control vector**. Adding a
direction steers toward the positive example. Projection removes the component
along the direction, optionally only on the positive side. Zero strength leaves
the model unchanged. Steering can reduce accuracy.

Chat uses the selection for replies and prompt enhancement. In Media Studio,
preview a draft before applying it to an open prompt or story field. You can
undo the draft while the field still holds it. **Reset vector** switches
steering off. Reloading clears the selection. Maps stay in the repository
and are listed only for their original model and recipe. Model weights,
saved shots and locked dialogue stay unchanged.

The API lists compatible maps with `GET /analyze/control-vector` and creates
one with `POST /analyze/control-vector`. For a single Chat Completions or
Responses request, include the returned ID in the following field.

```json
{"control_vector":{"id":"<saved output ID>","mode":"project-pos","strength":0.25}}
```

The modes are `add`, `project` and `project-pos`. Omit the field for ordinary
generation. The example illustrates the request format. In one Qwen3-4B-Instruct-2507
Q8_0 trial, steering preserved 40 of 42 neutral top choices and missed the
preservation target.

## Agent tools

A [tool manual](internal/agenttool/manual.go) declares a tool's arguments,
effect class, and transport: Go functions, HTTP endpoints, fixed programs
without a shell, which receive only the variables their manual names over a
small base, MCP tools, sequenced JSON streams.
[cmd/agent-tool](cmd/agent-tool/main.go) publishes manuals to the store. The
[agent loop](internal/agentloop/coordinator.go) checks registration and
execution bounds; mutations need a completed inspection and exact approval and
record a durable receipt first. The serving executor refuses every destination
[outside public unicast](internal/agenttool/security.go), the list the media
fetcher uses: loopback, private, link-local, multicast, carrier-grade NAT,
documentation and reserved ranges. The operator executor admits them.

## Development and verification

The lead agent owns the scope of [docs/plan.json](docs/plan.json), prioritizes
work and files repairs. In both interactive and unattended runs, the lead
lands scope changes separately with `go run ./cmd/loop -land plan` in the trunk
checkout. [skill.md](skill.md) describes the checks for each step.

1. Take the next row: `go run ./cmd/plan -next`.
2. Land it: `go run ./cmd/loop -land <item>/<step>`. The
   [small gate](internal/landing/landing.go) (its package doc lists the stages)
   checks the tree, writes the message and commits with the step removed from the plan.
3. The improvement cycle measures the scorecard and files each decline as a row.
4. Scorecard gaps become the next rows.

The gate runs cheap, deterministic checks (format, fix, rules, form,
Linux/Windows vet, derive, verify, invariants, reached unit tests, and directly
edited GPU packages) before committing, and runs remaining reached slow/GPU suites
afterward. A failed re-test blocks unrelated landings until fixed.

For Go edits, the landing log estimates the slow tests the candidate touches
from their recorded passes. Each test counts once even when multiple changes
reach it. The time sums previous test durations. It can overlap with work
already due and excludes queue time. A drop in the number of current passes
means more results need verification. Failures are reported separately.

Run `go run ./cmd/loop -status` during a re-test to see how many checks
are current, failing or still due. The combined count appears when all
lanes report on the same revision. A newer commit may already be queued.
The time shown adds up the previous durations of the checks still due,
including any in progress. It excludes queue time and checks marked
untimed. Older runners report counts alone.

When a test method disappears, the checker follows its callers in the
earlier revision and any new tests that invoke them by name. This keeps
a fixture rename from invalidating tests that only read a field with
the same name as the old method.

The re-test log lists overlapping code changes. For an edit confined to one
named switch case, a previous zero counter can predict that the test will
miss the case again. The test still runs. The log compares the prediction
with the new counter and outcome. Missing counters give no credit.

Priorities are fewer components, facts classified once
through existing owners, and less repeated work; rules that matter are enforced
by the gate. The [loop driver](cmd/loop/main.go) supervises workers under
configured limits and operator stops.

Run tests under the landing's stable environment (recording passes/failures):

```bash
go run ./cmd/loop -run-tests -packages ./internal/recipe
go run ./cmd/validate -tests ./internal/recipe
```

A named device check queues for the card's turn first and starts go test only once it holds it, so no
`-timeout` has to outlast the queue; the report gives the time queued apart from the time executed:

```bash
go run ./cmd/loop -run-tests -card -tags cudatest -packages ./internal/inference -run '^TestNextNMTPDeviceSpeculationLossless$'
```

Device checks are the `cudatest` tests the landing's cuda lane runs, browser checks
are the page acceptances its webui lane runs under go test with
`OVERGO_WEBUI_LANE=1`, and installed models are checked with `go run ./cmd/validate -smoke`.

### Benchmarking repeated edits on Flash-Next

Flash-Next loads the converted BF16 and F16 weights needed for decoding
before sizing its GPU expert cache. This reserves space for the first
decode round even when the cache uses the remaining device memory.

Use `go run ./cmd/benchmark -draft draft.gguf -tokens 128 model.gguf "prompt"`
to measure the served Strata suffix and MTP policy. Add
`-lookup-calibration edits.json` to try longer matches with fixed expert
placement. Supply a JSON array of separate edit prompts with enough repeated
text for all eight window widths. If preparing the graphs moves experts
off the GPU, the first pass counts as setup. Calibration requires two
passes with the same GPU expert count and matching tokens. Only the
last pass supplies window costs. A later change in the count stops the
benchmark. The report includes setup in calibration time, the device
expert count, prompt digest, measured costs and counts of wider offers.
These options use greedy single-sequence decoding and leave serving
defaults unchanged.

On six development edits outside calibration, Flash-Next IQ4_XS with the
Q2_0 draft matched all 518 tokens in each of five pairs. The combined
rate rose from 68.47 to 71.08 tokens/s on a 48 GiB RTX 4090 D. The
ordinary-text check used no wider windows. This experiment does not
establish a speed on a 24 GiB RTX 3090.

## References

- [API manifest](docs/api_manifest.json) — commands, routes, typed contracts
- Benchmark report — `go run ./cmd/benchmark-report` prints evaluation and performance results
- Model catalog — `go run ./cmd/validate -models`
- Media report — `go run ./cmd/validate -media markdown` (`-media json` for the typed projection)
- [Training compatibility](docs/TRAINING_COMPATIBILITY.md) — training evidence and scope
- [Compatibility matrix](docs/COMPATIBILITY.md) — features and verification references
- [Unicode normalization](internal/unicodenorm/NFC.md) — tokenizer behavior and table provenance
- [OLMoE reference fixtures](internal/parity/testdata/README.md) — how the structural and generation checks differ
- [Development plan](docs/plan.json) — current work and completion checks
- [License](LICENSE) and [software bill of materials](SBOM.cdx.json)
