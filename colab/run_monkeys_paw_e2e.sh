#!/usr/bin/env bash
# run_monkeys_paw_e2e.sh: End-to-end BookStudio smoke/live test on Colab L4 using
# W. W. Jacobs' "The Monkey's Paw (Opening Test)".
# Usage:
#   bash colab/run_monkeys_paw_e2e.sh dry
#   bash colab/run_monkeys_paw_e2e.sh hybrid [Qwen2.5-1.5B-Instruct]
set -euo pipefail

MODE="${1:-dry}"
LLM_MODEL="${2:-Qwen2.5-1.5B-Instruct}"
VIDEO_MODEL="${3:-}"
TTS_MODEL="${4:-drama-3}"
STUDIO_URL="${BOOKSTUDIO_URL:-http://127.0.0.1:8090}"
SWAP_URL="${OVERGO_SWAP_URL:-http://127.0.0.1:8085}"

python3 - "$MODE" "$LLM_MODEL" "$VIDEO_MODEL" "$TTS_MODEL" "$STUDIO_URL" "$SWAP_URL" << 'PY'
import json, sys, time, urllib.request

mode, llm_model, video_model, tts_model, studio_url, swap_url = sys.argv[1:7]

def req(method, url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(r, timeout=300) as resp:
        return json.loads(resp.read().decode())

examples = req("GET", f"{studio_url}/api/examples")["examples"]
ex = next(e for e in examples if e["id"] == "monkeys-paw-opening")

cfg = req("GET", f"{studio_url}/api/health")["default_cfg"]
cfg["overgo_url"] = swap_url
cfg["max_shots_per_chapter"] = 2
cfg["width"] = 480
cfg["height"] = 320
cfg["fps"] = 16
cfg["upscale_scale"] = 2

if mode == "dry":
    cfg["dry_run"] = True
    cfg["hybrid_fallback"] = False
    title = "The Monkey's Paw (Colab L4 Dry-Run)"
else:
    cfg["dry_run"] = False
    cfg["hybrid_fallback"] = True
    cfg["llm_model"] = llm_model
    if tts_model:
        cfg["tts_model"] = tts_model
    if video_model:
        cfg["video_engine"] = "overgo-wan"
        cfg["video_model"] = video_model
        cfg["use_speed_lora"] = False
    title = f"The Monkey's Paw (Colab L4 Live GPU: {llm_model} + {tts_model or 'tts'} + {video_model or 'hybrid'})"

proj = req("POST", f"{studio_url}/api/projects", {
    "title": title,
    "book_text": ex["book_text"],
    "config": cfg,
})
pid = proj["id"]
plan = proj["vram_plan"]
print(f"Created project {pid}: {title}")
print(f"VRAM Plan: tier={plan.get('tier_label')} budget={plan.get('budget_vram_gb')}GB peak={plan.get('peak_across_stages_gb')}GB steps={plan.get('recommended_steps')} max_frames={plan.get('max_frames_per_segment')}")

t0 = time.time()
req("POST", f"{studio_url}/api/projects/{pid}/run", {})

for _ in range(180):
    cur = req("GET", f"{studio_url}/api/projects/{pid}")
    st = cur["status"]
    if st in ("completed", "failed", "paused"):
        break
    time.sleep(1.0)

elapsed = time.time() - t0
print(f"Final status={cur['status']} elapsed={elapsed:.1f}s err={cur.get('last_error','')}")
chars = [c["name"] for c in cur.get("characters", [])]
shots = sum(len(sc.get("shots", [])) for ch in cur.get("chapters", []) for sc in ch.get("scenes", []))
print(f"Characters ({len(chars)}): {chars}")
print(f"Shots: {shots} | Composite: {cur.get('composite_path')} | Subtitles: {cur.get('subtitles_path')} | Upscaled: {cur.get('upscaled_path')}")
for stage, summary in cur.get("stage_status", {}).items():
    print(f"  - {stage:15s}: {summary['status']:9s} ({summary['completed']}/{summary['total']}) swaps={summary['model_swaps']} note={summary.get('note','')}")
if cur["status"] != "completed":
    sys.exit(1)
PY
