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
[Measured improvement](#measured-improvement) · [Training](#training) ·
[Development](#development-and-verification) · [References](#references)

## At a glance

<!-- summary: go run ./cmd/validate -readme writes it from the newest scorecard record -->
Derived from `scorecard-20261206T210651Z` (commit `948e194a4082`, Ryzen 9 9950X + NVIDIA RTX 4090 D 48 GiB, Linux; Windows last tested 2026-12-05):

- **Active coverage:** 38 served models across 14 tasks, plus 10 active training recipes.
- **Reliability:** 49 of 49 measured rows recorded 0% failures across their newest window.
- **Text throughput (warm):** up to 548 tok/s decode (`Qwen2.5-0.5B`); up to 66,978 tok/s 4K prompt processing (`Qwen2.5-0.5B`).
- **Top text quality:** `MMLU-Pro` 0.682 (`Qwen3.8 Flash Next`).
- **Top text-to-image quality:** 0.924 TIFA image-question accuracy (`Krea-2-Turbo`).
- **Fastest user-size video clip:** 18.2 s (`LiveEdit`).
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

### Served models

Every model with an active recipe, as the newest scorecard record measured it on
the reference PC (Ryzen 9 9950X, NVIDIA RTX 4090 D 48 GiB, Linux; see Quick
start for Windows status), every row served and scored locally. All 33 chosen
models' serving speeds, generation times, and peak device memory in the tables
below come from the Linux run at `948e194a4`; five carried unchosen or
measured-once rows (`Qwen3.5-9B`, `gemma-4-12B-it` bf16, `Self-Forcing`,
`qwen25-05b-judged-proof`, and `qwen25-05b-order-25`) were measured on Windows
11 on the same PC. Held-out quality scores carried forward by content identity
were measured on Windows 11 on the same PC, except `gemma-4-12B-it` IFEval
(measured on Linux). Modality is the
kind of data a model works in; input → output is what a request gives it and
what it answers. Held-out quality is each reading the scorecard shows first for
one of the model's tasks, with its standard error, the cases it rests on, the
answers it counted wrong because they named no option, and where it does not
clear what a constant answer scores. Peak device memory is the most a measured
attempt held on the card; "host" marks a model that runs on the CPU, and — a
cell this record did not measure, whose reason the scorecard gives. Speed is
reported warm and follows the table. The full scorecard, with failure rate, load
time and setup steps, is `go run ./cmd/validate -scorecard`; beyond these active
models, registered architecture profiles are listed by
`go run ./cmd/validate -models`.

<!-- served-model table: go run ./cmd/validate -readme writes it from the newest scorecard record -->
Read from the record `scorecard-20261206T210651Z`.

| Model | Modality | Input → output | Held-out quality | Peak device memory |
| --- | --- | --- | --- | --- |
| Qwen3.8 Flash-Next (80B MoE, UD-IQ4_XS) | text, vision-language | text → text; image → text | MMLU-Pro 0.682 ±0.013 on 1,209 cases; image questions 0.469 ±0.062 on 64 cases | 46.6 GiB |
| Qwen3.8-27B (Q6_K) | text, vision-language, video-language | text → text; image or video → text | MMLU-Pro 0.629 ±0.014 on 1,209 cases; image questions 0.484 ±0.031 on 256 cases | 25.4 GiB |
| Qwen3.5-9B (Q8_0) | text | text → text | BBH 0.624 ±0.02 on 577 cases | 11.6 GiB |
| Qwen3.5-4B | text | text → text | MMLU-Pro 0.501 ±0.014 on 1,209 cases | 10.3 GiB |
| gemma-4-12B-it (fp8, its own files) | text | text → text | MMLU-Pro 0.485 ±0.014 on 1,209 cases | 18.2 GiB |
| gemma-4-12B-it (bf16, its published files) | text, vision-language | text → text; image → text | IFEval 0.891 on 55 cases | 26.3 GiB |
| gemma-4-E4B-it | text, vision-language, audio-language | text → text; audio or image → text | MMLU-Pro 0.413 ±0.014 on 1,209 cases; word error rate 0.0191 ±0.005 on 32 cases | 19.6 GiB |
| Bonsai-27B (Q1_0) | text | text → text | MMLU-Pro 0.393 ±0.014 on 1,209 cases | 8.5 GiB |
| MiniCPM5-1B | text | text → text | MMLU-Pro 0.285 ±0.013 on 1,209 cases | 3.5 GiB |
| Qwen2.5-0.5B (f16) | text | text → text | MMLU-Pro 0.182 ±0.011 on 1,209 cases | 2.0 GiB |
| qwen25-05b-judged-proof (trained from Qwen2.5-0.5B) | text | text → text | BBH 0.326 ±0.02 on 577 cases, within its noise of a constant answer | 2.9 GiB |
| qwen25-05b-order-25 (trained from Qwen2.5-0.5B) | text | text → text | BBH 0.303 ±0.019 on 577 cases, within its noise of a constant answer | 2.9 GiB |
| Unlimited-OCR (bf16) | text, vision-language | text → text; image → text, row by row | BBH 0.3 ±0.019 on 577 cases, within its noise of a constant answer | 8.9 GiB |
| Carbon-500M (f16) | genomic | DNA sequence → DNA sequence | DNA perplexity 910 on 128 cases | 1.7 GiB |
| Fractale-350M-base | text | text → text, carrying notes between chunks | carried gain (WikiText-2) 5.64 on 37 cases | host |
| needle | function calling | text → function call | BFCL simple calls 0.255 ±0.022 on 400 cases | host |
| Hy-Embodied-RxBrain-1.0 | vision-language | image + question → answer | image questions 0.625 ±0.061 on 64 cases, not a measure of what the model is for | 3.5 GiB |
| Krea-2-Turbo | text-to-image | text → image | questions about the drawn picture 0.924 ±0.012 on 524 cases | 30.9 GiB |
| SenseNova-U1-8B-MoT-Infographic-V3 | text-to-image | text → image (infographics) | drawn text 1 on 100 cases | 31.9 GiB |
| SimpleDiffusion-TensorProductAttentionRope | image generation | noise → image, no caption | no held-out measure applies | 0.6 GiB |
| MOSS-Image-SFT | text-to-image | text → image; [trains adapters](docs/MOSS_IMAGE.md) | questions about the drawn picture 0.922 ±0.012 on 524 cases | 13.9 GiB |
| Un-0 | image generation, video generation | class → 8×8 picture or 12-frame clip (a 120 kB toy model) | no held-out measure applies | host |
| Wan2.1-T2V 1.3B | text-to-video | text → video | questions about the caption 0.914 ±0.025 on 128 cases | 9.6 GiB |
| Wan2.1-Fun-1.3B-InP | video generation | start/end image + text → video | no held-out measure applies | 12.7 GiB |
| Wan2.1-Fun-1.3B-Control | video generation | video + text → video (depth-guided redraw) | no held-out measure applies | 15.3 GiB |
| Wan2.1-Fun-1.3B-Camera | video generation | image + camera move + text → video | no held-out measure applies | 13.4 GiB |
| Self-Forcing (Wan2.1-T2V 1.3B, distilled) | text-to-video | text → video | questions about the caption 0.814 ±0.025 on 237 cases | 29.1 GiB |
| LiveEdit | video editing | video + instruction → video | questions about the edit 0.844 ±0.045 on 64 cases | 23.9 GiB |
| Wan2.1 VAE | video autoencoder | video frame → frame (reconstruction) | PSNR (dB, 480 × 832) 41.4 on 128 cases | 2.8 GiB |
| ViTXL_n08 | image autoencoder | image → image (reconstruction) | PSNR (dB, 256 × 256) 20.5 on 128 cases | host |
| webssl-dino300m-full2b-224 | image embedding | image → embedding | scene retrieval 0.458 ±0.023 on 483 cases | host |
| webssl-dino-to-rae-bridge | image autoencoder | image → image through a fitted bridge | PSNR (dB, 256 × 256) 18.2 on 128 cases | host |
| granite-speech 470M | speech recognition | speech → text | word error rate 0.00889 ±0.0035 on 32 cases | 1.0 GiB |
| nemotron-3.5-asr-streaming-0.6b | speech recognition | speech → text, streaming | word error rate 0.0305 ±0.0092 on 32 cases | host |
| pocket-tts | speech synthesis | text → speech | word error rate (re-transcribed) 0.0216 on 64 cases | host |
| timesfm-2.5-200m | time series | numeric series → forecast | mean absolute error 2.24 ±0.22 on 11 cases | host |
| timesfm-3.0 | time series | numeric series → forecast | mean absolute error 2.18 on 30 cases | host |
| tabfm-1.0.0 | tabular | table → class | table accuracy 0.724 ±0.023 on 7 cases, within its noise of a constant answer | host |
<!-- end of the served-model table -->

<!-- training line: go run ./cmd/validate -readme writes it from the training specifications and the newest scorecard record -->
Training, by the strongest tier of each recipe's evidence in the [training report](docs/TRAINING_COMPATIBILITY.md): `capability-measured`, a held-out measure of what training changed, for MOSS-Image-SFT; `real-artifact-smoke`, a bounded run on the real model, of 1 to 200 steps, which shows the route runs and not that training converges, for Bonsai-27B-Q1, Carbon-500M, Fractale-350M, gemma-4-12B-it-fp8, gemma-4-E4B-it-bf16-GGUF, Hy-Embodied-RxBrain-1.0, Krea-2-Turbo, LiveEdit, Needle-seq2seq, Pocket-TTS, Qwen3.5-4B, Qwen3.5-9B-Q8, SenseNova-U1-8B-MoT, SimpleDiffusion-TPA-Rope, TabFM-1.0-classification, TabFM-1.0-regression, TimesFM-2.5-200M, Un-0, Unlimited-OCR, Wan2.1-T2V-1.3B. Held-out verdicts in the record: Qwen2.5-0.5B, token accuracy 0.517 ±0.0078 against its base's 0.5 on 24 cases; tabfm-1.0.0-pytorch, table accuracy 0.729 ±0.021 against its base's 0.724 on 7 cases, within its noise of a constant answer.
<!-- end of the training line -->

### Speed

Prompt processing (pp) is a fresh prompt's tokens over the time to its first
token, read on a model already loaded after one unmeasured prompt of that size,
so it includes each request's fixed costs; token generation (tg) is generated
tokens over decode time on a request again on the loaded model.

<!-- speed table: go run ./cmd/validate -readme writes it from the newest scorecard record -->
| Model | pp, about 4,096 tokens | pp, about 16,384 tokens | tg |
| --- | --- | --- | --- |
| Bonsai-27B-Q1_0 | 1,869 tok/s, 4,096 tokens in 2.19 s | 1,517 tok/s, 16,384 tokens in 10.80 s | 55 tok/s |
| Carbon-500M | 60,890 tok/s, 4,096 tokens in 0.07 s | — | 519 tok/s |
| MiniCPM5-1B | 39,632 tok/s, 4,097 tokens in 0.10 s | 18,504 tok/s, 16,385 tokens in 0.89 s | 360 tok/s |
| Qwen2.5-0.5B | 66,978 tok/s, 4,096 tokens in 0.06 s | 36,668 tok/s, 16,384 tokens in 0.45 s | 548 tok/s |
| Qwen3.5-4B | 10,216 tok/s, 4,096 tokens in 0.40 s | 6,050 tok/s, 16,384 tokens in 2.71 s | 100 tok/s |
| Qwen3.5-9B | 5,854 tok/s, 4,096 tokens in 0.70 s | 4,310 tok/s, 16,384 tokens in 3.80 s | 98 tok/s |
| Qwen3.8 Flash Next | 2,714 tok/s, 4,096 tokens in 1.51 s | 3,314 tok/s, 16,384 tokens in 4.94 s | 159 tok/s |
| Qwen3.8-27B | 1,831 tok/s, 4,096 tokens in 2.24 s | 1,497 tok/s, 16,384 tokens in 10.94 s | 49 tok/s |
| Unlimited-OCR-bf16 | 24,224 tok/s, 4,096 tokens in 0.17 s | 20,526 tok/s, 16,385 tokens in 0.80 s | 474 tok/s |
| gemma-4-12B-it | 3,110 tok/s, 4,097 tokens in 1.32 s | 2,780 tok/s, 16,385 tokens in 5.89 s | 36 tok/s |
| gemma-4-12B-it-fp8 | 3,718 tok/s, 4,097 tokens in 1.10 s | 3,158 tok/s, 16,385 tokens in 5.19 s | 49 tok/s |
| gemma-4-E4B-it | 9,510 tok/s, 4,097 tokens in 0.43 s | 7,381 tok/s, 16,385 tokens in 2.22 s | 69 tok/s |
| qwen25-05b-judged-proof | 36,198 tok/s, 4,096 tokens in 0.11 s | 25,247 tok/s, 16,384 tokens in 0.65 s | 326 tok/s |
| qwen25-05b-order-25 | 36,308 tok/s, 4,096 tokens in 0.11 s | 25,258 tok/s, 16,384 tokens in 0.65 s | 331 tok/s |

| Model | time at the size a person asks for | time of the scorecard's timing request | where its newest attempt at a person's size went |
| --- | --- | --- | --- |
| Krea-2-Turbo | 57.9 s (2048 x 2048, 8 steps, flow Euler, shift 3.158) | 13.5 s (512 x 512, 4 steps, flow Euler, shift 3.158) | 57.9 s: picture prompt encoded 6.2 s, picture denoised 49.0 s |
| LiveEdit | 18.2 s (832 x 480, 33 frames, 4 steps, chunk-causal flow) | 18.3 s (832 x 480, 21 frames, 4 steps, chunk-causal flow) | 17.5 s: files beside the model named 4.3 s, text encoder run 4.1 s, model session leased 1.9 s, source clip encoded 1.3 s, denoising pass 2.7 s, clip decoded 1.8 s |
| MOSS-Image-SFT-797fa8e678b4f | 57.5 s (1024 x 1024, 50 steps, flow Euler, guidance 3, shift 5) | 57.9 s (1024 x 1024, 50 steps, flow Euler, guidance 3, shift 5) | 56.0 s: picture prompt encoded 3.9 s, picture denoised 51.1 s |
| Self-Forcing | 30.1 s (832 x 480, 81 frames, 4 steps, chunk-causal flow, guidance 1, shift 5) | 30.0 s (832 x 480, 81 frames, 4 steps, chunk-causal flow, guidance 1, shift 5) | 30.1 s: model session leased 3.6 s, text encoder run 5.1 s, denoising pass 11.3 s, clip decoded 8.0 s |
| SenseNova-U1-8B-MoT-Infographic-V3 | 125.8 s (2048 x 2048, 50 steps, flow Euler, guidance 4.5, shift 3) | 11.1 s (512 x 512, 4 steps, flow Euler, guidance 4.5, shift 3) | 132.1 s: model session leased 12.4 s, model.routed-image-integrate 118.7 s |
| SimpleDiffusion-TensorProductAttentionRope | — | 0.7 s (256 x 256, 8 steps, Euler) | — |
| Un-0 | — | 0.1 s (8 x 8, 4 steps, Kuramoto Euler) | — |
| Un-0 | 0.1 s (16 x 16, 8 frames, 4 steps, Kuramoto Euler) | 0.1 s (16 x 16, 12 frames, 4 steps, Kuramoto Euler) | 0.1 s: model.oscillator-video-decode 0.0 s, (no part names) 0.1 s |
| Wan2.1-Fun-1.3B-Camera | 112.4 s (832 x 480, 81 frames, 20 steps, uni_pc / simple, guidance 6, shift 8) | 12.4 s (64 x 64, 5 frames, 2 steps, uni_pc / simple, guidance 6, shift 8) | 112.4 s: clip denoised 92.7 s |
| Wan2.1-Fun-1.3B-Control | 197.8 s (960 x 544, 77 frames, 20 steps, uni_pc / simple, guidance 6, shift 5) | 12.2 s (64 x 64, 5 frames, 2 steps, uni_pc / simple, guidance 6, shift 5) | 198.5 s: clip denoised 168.0 s |
| Wan2.1-Fun-1.3B-InP | 120.7 s (480 x 768, 81 frames, 20 steps, uni_pc / simple, guidance 6, shift 5) | 11.8 s (64 x 64, 5 frames, 2 steps, uni_pc / simple, guidance 6, shift 5) | 120.7 s: clip denoised 101.2 s |
| Wan2.1-T2V-1.3B | 244.5 s (832 x 480, 81 frames, 50 steps, flow UniPC, guidance 6, shift 5) | 13.1 s (32 x 16, 21 frames, 2 steps, flow UniPC, guidance 6, shift 5) | 244.4 s: clip denoised 228.1 s |
<!-- end of the speed table -->

### FLUX.2 Klein 4B generation candidate

Overgo rendered the requested red cup at both sizes. **Performance fell short
of stable-diffusion.cpp, and quality parity remains inconclusive.** This
candidate runs independently of active recipes. To draw from the
[pinned Omarchy fileset](internal/scorecard/workflow_references.json), set
`FILESET` to its `004c5cd45fc1b6f0` directory and choose a new output directory.

```sh
go run ./cmd/evaluate -model-path "$FILESET" -render-klein 'A red cup on the table.' \
  -render-set width=1344,height=768 -seed 42 -cases 2 -media-out "$OVERGO_DATA_ROOT/experiments/klein-example"
```

Both engines used the same Q8_0 transformer and Qwen3 encoder, Flux2 VAE,
four Euler steps and CFG 1. Each ran alone on the RTX 4090 D with Linux
driver 620.85.02. These are single observations with a fresh process and
the OS file cache retained. The two requests used the same prompt.

| 1344×768 | Overgo `8b4ee55c7` | sd-server `532d2c15c4` |
| --- | ---: | ---: |
| Setup | 5.019 s | 0.603 s |
| First request, seed 42 | 4.833 s | 2.785 s |
| Setup through first PNG | 9.852 s | 3.388 s |
| Warm request, seed 43 | 4.699 s | 1.399 s |
| Peak card use sampled every 100 ms | 12,303 MiB | 11,062 MiB |

Native setup includes fileset verification. Requests end at PNG encoding,
before evidence writes. Only the transformer stays resident. The encoder
and VAE reload for the warm request. Server setup includes container launch
through readiness. HTTP times include polling and base64 decoding. Server
jobs took 2.734 s and 1.365 s, with a conditioning cache hit on the second.
Fantasi UI latency and run-to-run variation remain unmeasured.

At seed 42 the instrumented upstream build matched the stock server's wide
image pixel for pixel. Native token IDs and sigma values matched upstream
at both sizes. Relative L2 errors for square (1024×1024) and wide were
about 5×10⁻⁸ for noise and 3.36% for hidden states, then 6.88% and 4.59%
for first velocity and 22.74% and 17.31% for the packed VAE input.

The local Qwen3.8-27B judge identified the red cup in the external square
image. This checks one question. The existing `-heldout-tifa klein-power`
design needs 7,198 independent families to certify 80% power at a five-point
margin under its conservative bound. At most 3,657 remain. No sealed cases
were spent, so neither overall quality nor family-specific harms are known.

With the retained data root, replay the comparison without a GPU draw using
`go test -v -count=1 -tags=modeltest ./cmd/evaluate -run '^TestFlux2Klein4BMatchedVerdict$'`.
The receipts, HTTP client, jobs and images live under `experiments/klein-4b`
and the independent tensors under `references/flux2-klein-4b/532d2c15c4`.

### ComfyUI workflow reference parity

Overgo's warm user-size wall time and peak device memory are compared with an
external workflow reference only on the machine the reference was measured on:
each reference in
[workflow_references.json](internal/scorecard/workflow_references.json) names
its machine (host, operating system and architecture, as a run's environment
names one), and a scorecard compares only the readings of its own machine with
it, saying so where no reference stands on its machine. The official Wan 2.1
1.3B workflow recordings (`ComfyUI 0.46.0`) were measured on Windows 11 (`AI`,
on the same Ryzen 9 9950X + NVIDIA RTX 4090 D 48 GiB), so no Linux reading is
compared with them; functional frame-floor parity is held in
[path_comparisons.json](internal/scorecard/path_comparisons.json):

<!-- workflow-parity: go run ./cmd/validate -readme writes it from the newest scorecard record and internal/scorecard/workflow_references.json -->
| Model | Workflow | Reference | Measured on | Overgo warm time | Reference warm time | Overgo peak memory | Reference peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wan2.1-T2V-1.3B | `t2v-81f` | ComfyUI 0.46.0 | AI (windows/amd64) | — | 229.2 s | — | 12.6 GiB |
| Wan2.1-Fun-1.3B-InP | `inp-published` | ComfyUI 0.46.0 | AI (windows/amd64) | — | 103.5 s | — | 13.7 GiB |
| Wan2.1-Fun-1.3B-Control | `control-published` | ComfyUI 0.46.0 | AI (windows/amd64) | — | 169.8 s | — | 14.7 GiB |
| Wan2.1-Fun-1.3B-Camera | `camera-zoom-in` | ComfyUI 0.46.0 | AI (windows/amd64) | — | 93.2 s | — | 13.8 GiB |

Workflow references:
- Wan2.1-T2V-1.3B video-gen: no reference stands on the machine this record does not name, so none of its readings is compared with one; ComfyUI 0.46.0's (t2v-81f) was measured on AI (windows/amd64).
- Wan2.1-Fun-1.3B-InP video-gen: no reference stands on the machine this record does not name, so none of its readings is compared with one; ComfyUI 0.46.0's (inp-published) was measured on AI (windows/amd64).
- Wan2.1-Fun-1.3B-Control video-gen: no reference stands on the machine this record does not name, so none of its readings is compared with one; ComfyUI 0.46.0's (control-published) was measured on AI (windows/amd64).
- Wan2.1-Fun-1.3B-Camera video-gen: no reference stands on the machine this record does not name, so none of its readings is compared with one; ComfyUI 0.46.0's (camera-zoom-in) was measured on AI (windows/amd64).
<!-- end of the workflow-parity -->

Strata, on the same PC and model (measured on Windows 11, Ryzen 9 9950X + RTX
4090 D 48 GiB), processes Flash-Next's 4,096-token prompt at 1,850 tok/s and its
16,384-token prompt at 3,290 tok/s, and generates 135 tok/s on its own bench's
short chat and 145 tok/s on agent turns. A conversation of 237,290 tokens is
read in 2m16s, every later question answered in about 0.8 s, and a question that
branches off an earlier turn of such a conversation is answered from the
context already read, in about 1.3 s.

### Sample outputs

Each sample is named by the SHA-256 of its bytes, so it is checkable against
the run that produced it. A timing request is an output of the attempts the
scorecard reads, exported from the store into [assets](assets) by
`go run ./cmd/validate -export-samples -media-scope measured`; its
time and memory are in the tables above, written from the scorecard. A sample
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
shift 5, seed 2026, drawn on Windows 11 on 2026-11-13 at eb197def6 in 36 s. The scorecard's
timing request has the same settings.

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

**pocket-tts, text → speech.** "Once upon a time, in a quiet valley, a small
fox learned to sing.", voice alba: 5.4 s of 24 kHz audio in 2.6 s on the host
(Windows 11; 2.5 s on Linux in `scorecard-20261206T210651Z`;
[WAV](assets/e845e24c17cae1270136a1aac2feb680c79e81c842a243ef2e69def47db8bc4a.wav)).

**granite-speech 470M and nemotron, speech → text.** The same held-out
LibriSpeech clip (2.6 s for granite and 4.1 s on host for nemotron on Linux in
`scorecard-20261206T210651Z`; transcripts from the Windows 11 sample run).
granite: "my 1st and principal reason was
that they enforced beyond all resistance on any student who might attempt to
copy them this method of laying portions of distinct hue side by side".
nemotron: "My first and principal reason was that they
enforced beyond all resistance on any student who might attempt to copy them
this method of laying portions of distinct hue side by side."

**Hy-Embodied-RxBrain-1.0, image + question → answer.** On the model's own
demonstration picture, "What objects are on the stovetop, and where is the
green toy?" → "The stovetop holds a metal pot on the left burner", the
request's 12-token budget (7.5 s on Linux in `scorecard-20261206T210651Z`).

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

`cmd/train` is the one entry point. A registered recipe trains a checkpoint;
`-objective <alias>` trains a text model on a registered objective's training
split and publishes the model and the held-out verdict that binds it; `-route
<trainer>` runs a bounded family trainer by name. A training recipe activates on
the verification its first successful run records.

```powershell
go run ./cmd/train -route oscillatorimage -model Un-0 -steps 2
```

See the [optimizer](internal/hostoptimizer/optimizer.go) and
[training compatibility](docs/TRAINING_COMPATIBILITY.md) for implementation and
recorded runs.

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

[skill.md](skill.md) holds the development principles; [docs/plan.json](docs/plan.json)
holds priorities, dependencies, owners, and acceptance.

1. Take the next row: `go run ./cmd/plan -next`.
2. Land it: `go run ./cmd/loop -land <item>/<step>`. The
   [small gate](internal/landing/landing.go) (its package doc lists the stages)
   checks the tree, writes the message and commits with the step removed from the plan.
3. The improvement cycle measures the scorecard and files each decline as a row.
4. Scorecard gaps become the next rows.

The gate runs cheap, deterministic checks (format, fix, Linux/Windows vet,
rules, form, verify, invariants, reached unit tests, and directly edited GPU
packages) before committing, and runs remaining reached slow/GPU suites
post-commit as the commit's recorded re-test; a red re-test blocks unrelated
landings until fixed. Priorities are fewer components, facts classified once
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
