# Running Overgo on Google Colab (Google AI Ultra)

Overgo runs natively on Linux x86_64 with NVIDIA CUDA, supporting **A100 (`sm_80`)**, **L4 (`sm_89`)**, and **H100 (`sm_90`)** GPUs on Google Colab AI Ultra.

- On **L4 (`sm_89`)** and **H100 (`sm_90`)**, Overgo automatically uses its pinned `compute_89` PTX kernels (including native FP8 and SageAttention2 fast paths).
- On **A100 (`sm_80`)**, Overgo automatically selects its embedded Ampere `compute_80` PTX bundle (`internal/cuda/kernel/sm80/`) and routes FP8/Sage paths to Ampere's native BF16/FP16 Tensor Cores.

## Quick Start

1. Ensure the remote default branch is up to date via `go run ./cmd/loop -push` (or create a local tarball with `git archive --format=tar.gz -o /tmp/overgo-linux.tar.gz HEAD` to upload directly in Colab).
2. Open [`colab/overgo_colab.ipynb`](overgo_colab.ipynb) in Google Colab.
3. In Colab, go to **Runtime → Change runtime type** and select **A100**, **L4**, or **H100**.
4. Run Cells 1–4 to verify the GPU, optionally mount Google Drive for persistent `OVERGO_DATA_ROOT`, install Go, and build + smoke-test Overgo on the Colab GPU.

## Two Ways to Use Colab

### Mode 1: Standalone Workbench & CLI inside Colab
- Run Cell 6 in `overgo_colab.ipynb` to start `overgo-swap` on Colab and open the Overgo web workbench directly in your browser via Colab's native port proxy (`serve_kernel_port_as_window`), with no third-party tunnel required.
- Run Cell 8 for direct GPU training (`cmd/train`), recipe execution (`cmd/recipe`), evaluation (`cmd/evaluate`), and scorecards (`cmd/validate -scorecard`).

### Mode 2: Remote GPU Bridge to Local Linux Overgo
- Run Cell 7 in `overgo_colab.ipynb` to start an authenticated `overgo-server` behind a zero-account Cloudflare HTTPS tunnel (`https://*.trycloudflare.com`).
- On your local Linux machine, run the printed one-liner:
  ```bash
  ./colab/connect_local.sh --url https://xxxx.trycloudflare.com --key <api-key> --launch
  ```
- This registers `remote://colab/<model>` in your local OvergoDB store using Overgo's native `cmd/remote-provider`, automatically retiring any stale Colab endpoint from earlier sessions. Your local Overgo workbench and OpenAI/Anthropic APIs can then switch seamlessly between your local RTX 4090 D models and your Colab AI Ultra A100/H100 models.
- To disconnect/retire the Colab model later:
  ```bash
  ./colab/connect_local.sh --retire
  ```
