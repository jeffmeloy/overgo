#!/usr/bin/env python3
"""Stage-batched Colab L4 driver for Act I of W.W. Jacobs' 'The Monkey's Paw' (14 shots, 3 scenes).

Keeps ComfyUI (PRISM_DMAD_PDMD_int8 / MiniMax-H3-Image) and 100% GPU-resident
Swift-Qwen4-35B-A3B-LiberShift strictly isolated across stages (zero VRAM contention).
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

BOOKSTUDIO_URL = "http://127.0.0.1:8090"
COMFY_URL = "http://127.0.0.1:8188"
QWEN_URL = "http://127.0.0.1:8081"
DATA_DIR = Path("/content/overgo_data/bookstudio_act1")
PID_FILE = Path("/content/act1_pid.txt")
SCREENPLAY_PATH = Path("/content/overgo/internal/bookstudio/examples/monkeys_paw_full_screenplay.json")


def api(base: str, method: str, path: str, body=None, timeout: int = 300):
    headers = {"Content-Type": "application/json"} if body is not None else {}
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {e.code} {method} {base}{path}: {msg}") from e


def wait_http(url: str, timeout_sec: int = 90) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if 200 <= resp.status < 300:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def stop_comfy():
    subprocess.run(["pkill", "-f", "ComfyUI/main.py"], check=False)
    time.sleep(2)


def start_comfy():
    if wait_http(COMFY_URL + "/system_stats", timeout_sec=3):
        return
    stop_qwen()
    log = open("/content/comfyui.log", "a")
    subprocess.Popen(
        [
            "python3", "/content/ComfyUI/main.py",
            "--listen", "127.0.0.1", "--port", "8188",
            "--reserve-vram", "1.5",
            "--cache-none", "--mmap-torch-files", "--disable-pinned-memory",
        ],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    if not wait_http(COMFY_URL + "/system_stats", timeout_sec=90):
        raise RuntimeError("ComfyUI did not become ready on :8188")
    print("[comfy] ready on :8188 (--reserve-vram 1.5 --cache-none --mmap-torch-files --disable-pinned-memory)", flush=True)


def stop_qwen():
    subprocess.run(["pkill", "-f", "llama-server"], check=False)
    time.sleep(2)


def start_qwen():
    if wait_http(QWEN_URL + "/health", timeout_sec=3):
        return
    stop_comfy()
    search_roots = [
        Path("/content/overgo_data/models/Swift-Qwen4-35B-A3B-LiberShift"),
        Path("/content/overgo_data/models"),
        Path("/content/llama_cpp"),
    ]
    gguf = None
    mmproj = None
    for root in search_roots:
        if not root.exists():
            continue
        cands = [p for p in sorted(root.rglob("*Swift*Qwen4*Q3_K_M*.gguf")) if "mmproj" not in p.name.lower()]
        if cands:
            gguf = cands[0]
            mms = sorted(gguf.parent.glob("*mmproj*.gguf"))
            if mms:
                mmproj = mms[0]
            break
    if gguf is None:
        raise RuntimeError("No Swift-Qwen4 GGUF found under /content/overgo_data/models or /content/llama_cpp")
    env = os.environ.copy()
    cuda_dirs = [
        "/content/llama_cpp",
        "/content/llama_cpp/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64",
    ]
    env["LD_LIBRARY_PATH"] = ":".join(cuda_dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    cmd = [
        "/content/llama_cpp/llama-server",
        "-m", str(gguf),
        "-ngl", "99",
        "-fa", "on",
        "-c", "16384",
        "--spec-type", "draft-mtp",
        "--reasoning-budget", "0",
        "--host", "127.0.0.1",
        "--port", "8081",
    ]
    if mmproj is not None:
        cmd += ["--mmproj", str(mmproj)]
    log = open("/content/qwen4_act1.log", "w")
    subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    if not wait_http(QWEN_URL + "/health", timeout_sec=120):
        raise RuntimeError("Swift-Qwen4 llama-server did not become ready on :8081")
    print(f"[qwen4] 100% GPU-resident ready on :8081 ({gguf.name})", flush=True)


def ensure_bookstudio():
    if wait_http(BOOKSTUDIO_URL + "/api/health", timeout_sec=3):
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log = open("/content/bookstudio_act1.log", "a")
    subprocess.Popen(
        ["/content/bin/bookstudio", "-listen", "127.0.0.1:8090", "-data", str(DATA_DIR), "-comfy", COMFY_URL, "-overgo", QWEN_URL, "-live"],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    if not wait_http(BOOKSTUDIO_URL + "/api/health", timeout_sec=30):
        raise RuntimeError("bookstudio server failed to boot on :8090")
    print("[bookstudio] ready on :8090", flush=True)


def get_pid() -> str:
    if not PID_FILE.exists():
        raise RuntimeError("No /content/act1_pid.txt; run --phase init first")
    return PID_FILE.read_text().strip()


def phase_init():
    ensure_bookstudio()
    if PID_FILE.exists():
        pid = PID_FILE.read_text().strip()
        try:
            p = api(BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
            print(f"[init] reusing existing project {pid} ({p['title']})", flush=True)
            return
        except Exception:
            pass
    cfg = {
        "overgo_url": QWEN_URL,
        "comfy_url": COMFY_URL,
        "dry_run": False,
        "hybrid_fallback": True,
        "vram_budget_gb": 24.0,
        "host_ram_gb": 53.0,
        "gpu_name": "NVIDIA L4 (24 GB)",
        "compute_cap": "8.9",
        "width": 960,
        "height": 544,
        "fps": 24,
        "llm_model": "Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q3_K_M",
        "image_model": "minimax-h3-image",
        "vlm_model": "Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q3_K_M",
        "tts_model": "minimax-h3-native",
        "asr_model": "nemotron-3.5-asr-streaming-0.6b",
        "video_engine": "minimax-h3-ref2va",
        "video_model": "PRISM_DMAD_PDMD_int8.safetensors",
        "edit_model": "PRISM_DMAD_PDMD_int8.safetensors",
        "use_speed_lora": False,
        "normalize_audio": True,
        "burn_subtitles": False,
        "upscale_scale": 1,
        "video_steps": 8,
        "flavour_skill": "gothic_suspense",
        "latent_upscale": True,
        "refine_width": 1600,
        "refine_height": 896,
        "use_sparse_attention": True,
    }
    p = api(
        BOOKSTUDIO_URL,
        "POST",
        "/api/projects",
        {"title": "The Monkey's Paw — Act I (14-Shot Cinema)", "book_text": "W.W. Jacobs (1902) Part I", "config": cfg},
    )
    pid = p["id"]
    full = json.loads(SCREENPLAY_PATH.read_text())
    act1 = {
        "characters": [c for c in full["characters"] if c["id"] in ("char-mr-white", "char-herbert", "char-mrs-white", "char-morris")],
        "locations": [l for l in full["locations"] if l["id"] in ("loc-parlour-night", "prop-paw")],
        "chapters": [full["chapters"][0]],
    }
    imp = api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/import-screenplan", {"screenplan": act1})
    tr = api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/table-read", {})
    PID_FILE.write_text(pid)
    print(
        f"[init] created {pid}: shots={imp['continuity']['total_shots']} dur={imp['continuity']['total_duration_sec']:.1f}s "
        f"table_read_pass={tr['pass']} err={tr['error_count']} warn={tr['warning_count']}",
        flush=True,
    )
    if not tr["pass"]:
        raise RuntimeError(f"Table read failed: {tr}")


def run_until_stage_done(pid: str, stage: str):
    api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/run", {"stage": stage})
    t0 = time.time()
    last_print = ""
    while True:
        time.sleep(5)
        p = api(BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
        st = p.get("stage_status", {}).get(stage, {})
        cur = p.get("current_stage", "")
        line = f"[{stage} +{int(time.time()-t0)}s] cur={cur} status={st.get('status')} ({st.get('completed',0)}/{st.get('total',0)})"
        if line != last_print:
            print(line, flush=True)
            last_print = line
        if st.get("status") == "completed" or (cur != "" and cur != stage):
            api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/pause", {})
            print(f"[{stage}] COMPLETED in {int(time.time()-t0)}s (paused cleanly before next stage)", flush=True)
            return
        if p.get("status") in ("failed", "completed", "paused"):
            if st.get("status") != "completed":
                raise RuntimeError(f"Stage {stage} stopped with status={p.get('status')} err={p.get('last_error')}")
            return


def phase_assets():
    ensure_bookstudio()
    start_comfy()
    pid = get_pid()
    run_until_stage_done(pid, "assets")


def phase_direct():
    ensure_bookstudio()
    start_qwen()
    pid = get_pid()
    p = api(BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
    shots = [sh["id"] for ch in p["chapters"] for sc in ch["scenes"] for sh in sc["shots"]]
    t0 = time.time()
    for idx, sid in enumerate(shots, 1):
        ts = time.time()
        api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/direct", {}, timeout=240)
        print(f"[direct {idx}/{len(shots)}] {sid} directed in {time.time()-ts:.1f}s", flush=True)
    print(f"[direct] ALL {len(shots)} shots directed via GPU-resident Swift-Qwen4 in {time.time()-t0:.1f}s", flush=True)
    stop_qwen()


def phase_render():
    ensure_bookstudio()
    start_comfy()
    pid = get_pid()
    # Skip StageAudio (H3 native joint AV renders dialogue+SFX directly) by jumping straight to video_render!
    run_until_stage_done(pid, "video_render")


def phase_review():
    ensure_bookstudio()
    start_qwen()
    pid = get_pid()
    p = api(BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
    shots = [sh["id"] for ch in p["chapters"] for sc in ch["scenes"] for sh in sc["shots"]]
    t0 = time.time()
    summary = []
    for idx, sid in enumerate(shots, 1):
        ts = time.time()
        upd = api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/review", {}, timeout=240)
        sh = next(s for ch in upd["chapters"] for sc in ch["scenes"] for s in sc["shots"] if s["id"] == sid)
        rev = sh.get("review") or {}
        row = {
            "shot_id": sid,
            "pass": rev.get("pass"),
            "overall": rev.get("overall_score"),
            "char": rev.get("character_score"),
            "set": rev.get("setting_score"),
            "act": rev.get("action_score"),
            "findings": rev.get("findings") or [],
            "sec": round(time.time() - ts, 1),
        }
        summary.append(row)
        print(
            f"[review {idx}/{len(shots)}] {sid}: pass={row['pass']} overall={row['overall']} "
            f"(char={row['char']} set={row['set']} act={row['act']}) in {row['sec']}s",
            flush=True,
        )
    Path("/content/act1_review_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[review] ALL {len(shots)} shots reviewed in {time.time()-t0:.1f}s", flush=True)
    stop_qwen()


def phase_composite():
    ensure_bookstudio()
    pid = get_pid()
    try:
        dr = api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/export-draft", {})
        print(f"[draft] packet-copy draft: {dr}", flush=True)
    except Exception as e:
        print(f"[draft] skipped: {e}", flush=True)
    run_until_stage_done(pid, "composite")
    pdir = DATA_DIR / pid
    bundle = Path("/content/act1_monkeys_paw_bundle.tar.gz")
    with tarfile.open(bundle, "w:gz") as tf:
        tf.add(pdir, arcname=pid)
    print(f"[bundle] wrote {bundle} ({bundle.stat().st_size / (1024*1024):.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", required=True, choices=["init", "assets", "direct", "render", "review", "composite"])
    args = ap.parse_args()
    funcs = {
        "init": phase_init,
        "assets": phase_assets,
        "direct": phase_direct,
        "render": phase_render,
        "review": phase_review,
        "composite": phase_composite,
    }
    for ph in args.phases:
        print(f"=== PHASE: {ph} ===", flush=True)
        funcs[ph]()


if __name__ == "__main__":
    main()
