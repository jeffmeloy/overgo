#!/usr/bin/env python3
"""End-to-End From-Scratch BookStudio Production Driver (Colab L4).

Starts strictly from a raw story text file (no pre-authored screenplay JSON, no reused
character/location cards, no reused video takes) and runs every stage into one clean,
self-contained bundle directory:

  generate_<YYYYMMDD_HHMMSS>/
    source_story.txt
    project.json
    assets/                     (FLUX.1-Krea portraits/rooms/props + Kontext full-body sheets)
    video/<shot_id>/            (MiniMax H3 1344x768 Ref2VA clips + tails)
    dailies/                    (dailies reel + prioritized notes.md)
    nle_export/                 (FCPXML 1.10, FCP 7 XML, CMX3600 EDL)
    overgodb/                   (immutable content-addressed OvergoDB records)
    movie_<YYYYMMDD_HHMMSS>.mp4 (pure-Go cinema master w/ Victorian serif title & Act cards)
    movie_<YYYYMMDD_HHMMSS>.srt
    teaser_<YYYYMMDD_HHMMSS>.gif
    teaser_<YYYYMMDD_HHMMSS>.webp
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BOOKSTUDIO_BIN = "/content/bin/bookstudio"
BOOKSTUDIO_URL = "http://127.0.0.1:8090"
QWEN_URL = "http://127.0.0.1:8081"
COMFY_URL = "http://127.0.0.1:8188"
LLAMA_BIN = "/content/llama_cpp/llama-server"
COMFY_DIR = Path("/content/ComfyUI")


def api(base: str, method: str, path: str, body: dict | None = None, timeout: int = 300) -> dict:
    url = base.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} -> HTTP {e.code}: {detail[:600]}") from e


def wait_http(url: str, timeout_sec: int = 180) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status < 500:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def stop_comfy():
    subprocess.run(["pkill", "-f", "ComfyUI/main.py"], check=False)
    time.sleep(2)


def start_comfy():
    stop_qwen()
    if wait_http(COMFY_URL + "/system_stats", timeout_sec=4):
        print("[comfy] already healthy on :8188", flush=True)
        return
    print("[comfy] launching ComfyUI (--lowvram) on :8188...", flush=True)
    logf = open("/content/comfy_e2e_v4.log", "wb")
    subprocess.Popen(
        ["python3", str(COMFY_DIR / "main.py"), "--listen", "127.0.0.1", "--port", "8188", "--lowvram", "--disable-auto-launch"],
        stdout=logf,
        stderr=subprocess.STDOUT,
    )
    if not wait_http(COMFY_URL + "/system_stats", timeout_sec=120):
        raise RuntimeError("ComfyUI did not become ready on :8188")
    print("[comfy] READY on :8188", flush=True)


def stop_qwen():
    subprocess.run(["pkill", "-f", "llama-server"], check=False)
    time.sleep(2)


def start_qwen(llm_model_name: str = "Qwen3.8-27B-UD-Q5_K_M.gguf"):
    stop_comfy()
    if wait_http(QWEN_URL + "/health", timeout_sec=4):
        print("[qwen] already healthy on :8081", flush=True)
        return
    if "3.8-27b" in llm_model_name.lower():
        model_dir = Path("/content/overgo_data/models/Qwen3.8-27B")
        model_dir.mkdir(parents=True, exist_ok=True)
        gguf_path = model_dir / llm_model_name
        mmproj_path = model_dir / "mmproj-BF16.gguf"
        if not gguf_path.exists():
            url = f"https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/{llm_model_name}"
            print(f"[qwen] downloading {llm_model_name} (dense 27B Q5_K_M)...", flush=True)
            subprocess.run(["aria2c", "-x", "16", "-s", "16", "-k", "16M", "--continue=true", "-d", str(model_dir), "-o", llm_model_name, url], check=True)
        if not mmproj_path.exists():
            url = "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/mmproj-BF16.gguf"
            subprocess.run(["aria2c", "-x", "16", "-s", "16", "-k", "16M", "--continue=true", "-d", str(model_dir), "-o", "mmproj-BF16.gguf", url], check=True)
        extra_args = ["-c", "16384", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--reasoning-budget", "0", "--jinja"]
    else:
        model_dir = Path("/content/overgo_data/models/Swift-Qwen4-35B-A3B-LiberShift")
        ggufs = [p for p in sorted(model_dir.glob("*.gguf")) if "mmproj" not in p.name.lower()]
        mmprojs = sorted(model_dir.glob("*mmproj*.gguf"))
        if not ggufs or not mmprojs:
            raise RuntimeError(f"Swift-Qwen4 GGUF or mmproj missing under {model_dir}")
        gguf_path, mmproj_path = ggufs[0], mmprojs[0]
        extra_args = ["-c", "24576", "-ngl", "99", "-fa", "on", "--spec-type", "draft-mtp", "--reasoning-budget", "0", "--jinja"]
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = "/content/llama_cpp:" + env.get("LD_LIBRARY_PATH", "")
    print(f"[qwen] launching {gguf_path.name} on :8081...", flush=True)
    logf = open("/content/qwen_e2e_v5.log", "wb")
    subprocess.Popen(
        [
            LLAMA_BIN,
            "-m", str(gguf_path),
            "--mmproj", str(mmproj_path),
            "--alias", "Qwen-Director",
            "--host", "127.0.0.1",
            "--port", "8081",
            *extra_args,
        ],
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
    )
    if not wait_http(QWEN_URL + "/health", timeout_sec=180):
        raise RuntimeError(f"{gguf_path.name} llama-server did not become ready on :8081")
    print(f"[qwen] READY on :8081 ({gguf_path.name})", flush=True)


def ensure_bookstudio(data_dir: Path):
    subprocess.run(["pkill", "-f", BOOKSTUDIO_BIN], check=False)
    time.sleep(1)
    data_dir.mkdir(parents=True, exist_ok=True)
    logf = open("/content/bookstudio_e2e_v4.log", "wb")
    subprocess.Popen(
        [
            BOOKSTUDIO_BIN,
            "-listen", "127.0.0.1:8090",
            "-data", str(data_dir),
            "-overgo", QWEN_URL,
            "-comfy", COMFY_URL,
            "-vram-gb", "24",
            "-host-ram-gb", "53",
            "-live",
        ],
        stdout=logf,
        stderr=subprocess.STDOUT,
    )
    if not wait_http(BOOKSTUDIO_URL + "/api/health", timeout_sec=30):
        raise RuntimeError("bookstudio HTTP server did not start on :8090")
    print(f"[bookstudio] READY on :8090 (data={data_dir})", flush=True)


def run_single_stage(pid: str, stage: str, timeout_sec: int = 1800):
    api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/run", {"stage": stage})
    time.sleep(2.5)
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        p = api(BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
        ss = (p.get("stage_status") or {}).get(stage) or {}
        st = ss.get("status", "")
        cur = p.get("current_stage", "")
        if st == "completed":
            # Pause right away so the runner does not advance into the next GPU-conflicting stage.
            api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/pause", {})
            time.sleep(1.5)
            print(f"[stage:{stage}] COMPLETED ({ss.get('note', '')}) in {time.time()-t0:.1f}s", flush=True)
            return p
        if st == "failed" or p.get("status") == "failed":
            raise RuntimeError(f"stage {stage} failed: {ss.get('note') or p.get('last_error')}")
        if cur and cur != stage:
            api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/pause", {})
            time.sleep(1.5)
            return p
        time.sleep(4)
    raise RuntimeError(f"stage {stage} timed out after {timeout_sec}s")


def iter_shots(proj: dict) -> list[dict]:
    out = []
    for ch in proj.get("chapters") or []:
        for sc in ch.get("scenes") or []:
            for sh in sc.get("shots") or []:
                out.append(sh)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--story", required=True, help="Path to raw story .txt file")
    ap.add_argument("--title", default="The Monkey's Paw — W.W. Jacobs")
    ap.add_argument("--run-stamp", default="", help="YYYYMMDD_HHMMSS stamp (auto-generated when empty)")
    ap.add_argument("--out-root", default="/content/overgo_data/generations", help="Root dir for generate_<stamp>")
    ap.add_argument("--phases", default="screenplay,assets,direct,render,audit,composite")
    ap.add_argument("--target-beat-words", type=int, default=125)
    ap.add_argument("--max-shots-per-chap", type=int, default=6)
    ap.add_argument("--refine-w", type=int, default=1344)
    ap.add_argument("--refine-h", type=int, default=768)
    ap.add_argument("--llm-model", default="Qwen3.8-27B-UD-Q5_K_M.gguf", help="Dense 27B Q5_K_M or Swift-Qwen4 GGUF")
    ap.add_argument(
        "--video-model",
        default="Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w6a8_g32.safetensors",
        help="ComfyUI diffusion_models checkpoint (PRISM/10Eros merges auto-disable external Turbo-8 LoRA)",
    )
    args = ap.parse_args()

    stamp = args.run_stamp.strip() or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    gen_dir = Path(args.out_root) / f"generate_{stamp}"
    gen_dir.mkdir(parents=True, exist_ok=True)
    pid_file = gen_dir / "project_id.txt"
    story_dst = gen_dir / "source_story.txt"
    if not story_dst.exists():
        shutil.copy2(args.story, story_dst)
    story_text = story_dst.read_text(encoding="utf-8")

    phases = [x.strip() for x in args.phases.split(",") if x.strip()]
    ensure_bookstudio(gen_dir)

    # ── Phase 1: Raw Story -> Multi-Pass Dense 27B Screenplay + Lint + Polish Gate ──
    if "screenplay" in phases:
        start_qwen(args.llm_model)
        if pid_file.exists():
            pid = pid_file.read_text().strip()
            print(f"[screenplay] reusing project {pid}", flush=True)
        else:
            cfg = {
                "overgo_url": QWEN_URL,
                "comfy_url": COMFY_URL,
                "dry_run": False,
                "hybrid_fallback": False,
                "multi_pass_screenplay": True,
                "vram_budget_gb": 24.0,
                "host_ram_gb": 53.0,
                "gpu_name": "NVIDIA L4 (24 GB)",
                "compute_cap": "8.9",
                "width": 960,
                "height": 544,
                "fps": 24,
                "llm_model": "Qwen-Director",
                "image_model": "flux-krea-dev",
                "vlm_model": "Qwen-Director",
                "tts_model": "minimax-h3-native",
                "asr_model": "nemotron-3.5-asr-streaming-0.6b",
                "video_engine": "minimax-h3-ref2va",
                "video_model": args.video_model,
                "edit_model": args.video_model,
                "use_speed_lora": not ("prism" in args.video_model.lower() or "10eros" in args.video_model.lower()),
                "normalize_audio": True,
                "burn_subtitles": False,
                "upscale_scale": 1,
                "video_steps": 8,
                "flavour_skill": "gothic_suspense",
                "latent_upscale": True,
                "refine_width": args.refine_w,
                "refine_height": args.refine_h,
                "use_sparse_attention": True,
                "continuation_overlap_ratio": 0.50,
                "context_window_frames": 362,
                "target_beat_words": args.target_beat_words,
                "max_shots_per_chap": args.max_shots_per_chap,
            }
            p = api(BOOKSTUDIO_URL, "POST", "/api/projects", {
                "title": args.title,
                "book_text": story_text,
                "config": cfg,
            })
            pid = p["id"]
            pid_file.write_text(pid)
            print(f"[screenplay] created fresh project {pid} from {len(story_text.split())} words of raw prose", flush=True)

        p = run_single_stage(pid, "screen_plan", timeout_sec=2400)
        rep_auto = api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/script-auto-repair", {})
        gate = api(BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}/pre-render-gate")
        shots = iter_shots(rep_auto.get("project") or p)
        chars = (rep_auto.get("project") or p).get("characters") or []
        locs = (rep_auto.get("project") or p).get("locations") or []
        print(
            f"[screenplay] generated {len(shots)} shots, {len(chars)} characters, {len(locs)} locations/props; "
            f"pre-render-gate pass={gate.get('pass')} errors={gate.get('error_count')} warnings={gate.get('warning_count')}",
            flush=True,
        )
        api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/records/commit", {})
        subprocess.run([
            BOOKSTUDIO_BIN,
            "-data", str(gen_dir),
            "-screenplay-review", pid,
            "-screenplay-review-out", str(gen_dir / "screenplay_review.md"),
        ], check=False)
        if any(ph in phases for ph in ("assets", "render")):
            stop_qwen()

    pid = pid_file.read_text().strip()

    # ── Phase 2: FLUX.1-Krea + Kontext Character, Location, and Prop Cards ──
    if "assets" in phases:
        start_comfy()
        run_single_stage(pid, "assets", timeout_sec=1800)
        stop_comfy()

    # ── Phase 3: Live Dense 27B H3 Directing (Official Grammar + Multi-Turn Dialogue) ──
    if "direct" in phases:
        start_qwen(args.llm_model)
        p = api(BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
        shots = iter_shots(p)
        t0 = time.time()
        for idx, sh in enumerate(shots, 1):
            sid = sh["id"]
            if (sh.get("director_prompt") or "").strip():
                print(f"[direct {idx}/{len(shots)}] {sid} already directed (skip)", flush=True)
                continue
            ts = time.time()
            upd = api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/direct", {}, timeout=240)
            new_sh = next(s for s in iter_shots(upd) if s["id"] == sid)
            val = new_sh.get("director_validation") or {}
            print(f"[direct {idx}/{len(shots)}] {sid} directed [{val.get('status', 'ok')}] in {time.time()-ts:.1f}s", flush=True)
        print(f"[direct] ALL {len(shots)} shots directed in {time.time()-t0:.1f}s", flush=True)
        if any(ph in phases for ph in ("assets", "render")):
            stop_qwen()

    # ── Phase 4: MiniMax H3 1344x768 Ref2VA Render (Half-Overlap + SilentShot Guard) ──
    if "render" in phases:
        start_comfy()
        p = api(BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
        shots = iter_shots(p)
        t0 = time.time()
        for idx, sh in enumerate(shots, 1):
            sid = sh["id"]
            if sh.get("selected_attempt_id") and (sh.get("attempts") or []):
                print(f"[render {idx}/{len(shots)}] {sid} already rendered (skip)", flush=True)
                continue
            ts = time.time()
            upd = api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/regenerate", {
                "edit_instruction": "",
                "seed": sh.get("seed") or (8100 + idx * 17),
            }, timeout=3600)
            new_sh = next(s for s in iter_shots(upd) if s["id"] == sid)
            att = (new_sh.get("attempts") or [{}])[-1]
            print(
                f"[render {idx}/{len(shots)}] {sid} rendered -> {att.get('video_path', '?')} "
                f"({att.get('continuation_mode', '')}) in {time.time()-ts:.1f}s",
                flush=True,
            )
        print(f"[render] ALL {len(shots)} shots rendered in {time.time()-t0:.1f}s", flush=True)
        stop_comfy()

    # ── Phase 5: Zero-GPU Dailies Cutaway Audit + Live Qwen4 Multimodal VLM Review ──
    if "audit" in phases:
        dailies_dir = gen_dir / "dailies"
        dailies_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            BOOKSTUDIO_BIN,
            "-data", str(gen_dir),
            "-dailies", pid,
            "-dailies-mp4", str(dailies_dir / f"dailies_{stamp}.mp4"),
            "-dailies-notes", str(dailies_dir / "notes.md"),
        ], check=True)
        if (dailies_dir / "notes.md").exists():
            print("=== DAILIES NOTES ===", flush=True)
            print((dailies_dir / "notes.md").read_text(), flush=True)

        start_qwen(args.llm_model)
        p = api(BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
        shots = iter_shots(p)
        for idx, sh in enumerate(shots, 1):
            sid = sh["id"]
            ts = time.time()
            upd = api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/review", {}, timeout=240)
            new_sh = next(s for s in iter_shots(upd) if s["id"] == sid)
            rv = new_sh.get("review") or {}
            print(
                f"[review {idx}/{len(shots)}] {sid} pass={rv.get('pass')} overall={rv.get('overall_score', 0):.2f} "
                f"(char={rv.get('character_score', 0):.2f} set={rv.get('setting_score', 0):.2f} act={rv.get('action_score', 0):.2f}) "
                f"in {time.time()-ts:.1f}s",
                flush=True,
            )
        if any(ph in phases for ph in ("assets", "render")):
            stop_qwen()

    # ── Phase 6: Pure-Go Victorian Serif Cinema Master + NLE XML/EDL + OvergoDB Commit ──
    if "composite" in phases:
        out_mp4 = gen_dir / f"movie_{stamp}.mp4"
        out_srt = gen_dir / f"movie_{stamp}.srt"
        out_gif = gen_dir / f"teaser_{stamp}.gif"
        out_webp = gen_dir / f"teaser_{stamp}.webp"
        nle_dir = gen_dir / "nle_export"
        subprocess.run([
            BOOKSTUDIO_BIN,
            "-data", str(gen_dir),
            "-composite-cinema", pid,
            "-display-title", args.title,
            "-title-preset", "victorian_gothic",
            "-out-mp4", str(out_mp4),
            "-out-srt", str(out_srt),
            "-teaser-gif", str(out_gif),
            "-teaser-webp", str(out_webp),
        ], check=True)
        subprocess.run([
            BOOKSTUDIO_BIN,
            "-data", str(gen_dir),
            "-export-nle", pid,
            "-nle-format", "all",
            "-nle-dir", str(nle_dir),
        ], check=True)
        api(BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/records/commit", {})
        print(f"[composite] COMPLETE -> {out_mp4} + {out_srt} + NLE XML/EDL + OvergoDB snapshot", flush=True)


if __name__ == "__main__":
    main()
