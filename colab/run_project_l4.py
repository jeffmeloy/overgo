#!/usr/bin/env python3
"""Resumable foreground BookStudio batch renderer for Colab L4/A100.

Features:
  - Runs strictly in foreground with line-buffered stdout + 60s heartbeats showing
    live ComfyUI sampling progress (prevents Colab 90-minute idle disconnects).
  - Starts /content/bookstudio in a detached session (start_new_session=True) so
    notebook interrupts never kill the Go server mid-flight.
  - Skips any shot that already has a valid rendered MP4 on disk (unless --force
    or explicitly named via --shots), making multi-hour runs 100% resumable.
  - Supports --shot-1-gate to pause after Clip 1 for full visual + audio inspection
    before committing GPU time to Shots 2..N.
  - Uploads each completed clip + final project.json to tmpfiles.org with retries
    so local incremental pulls can run well before the 60-minute expiry window.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

T0 = time.time()


def log(msg: str) -> None:
    dt = (time.time() - T0) / 60.0
    print(f"[+{dt:5.1f}m] {msg}", flush=True)


def upload_tmpfiles(path: str) -> str:
    for attempt in range(3):
        try:
            out = subprocess.check_output(
                ["curl", "-fsS", "-F", f"file=@{path}", "https://tmpfiles.org/api/v1/upload"],
                text=True,
                timeout=180,
            )
            return json.loads(out)["data"]["url"]
        except Exception as exc:
            log(f"WARN upload_tmpfiles attempt {attempt + 1} failed for {path}: {exc}")
            time.sleep(3)
    return ""


def comfy_last_progress(comfy_log: str) -> str:
    try:
        raw = subprocess.check_output(["tail", "-n", "5", comfy_log], text=True)
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        return lines[-1][-90:] if lines else ""
    except Exception:
        return ""


def ensure_bookstudio_server(binary: str, data_dir: str, comfy_url: str, listen: str, vram_gb: float, host_ram_gb: float, log_path: str) -> None:
    health_url = f"http://{listen}/api/health"
    try:
        urllib.request.urlopen(health_url, timeout=2).read()
        log(f"BookStudio already alive on http://{listen}")
        return
    except Exception:
        pass
    env = os.environ.copy()
    env["PATH"] = "/usr/local/go/bin:" + env.get("PATH", "")
    log_f = open(log_path, "a")
    subprocess.Popen(
        [
            binary,
            "-listen", listen,
            "-comfy", comfy_url,
            "-data", data_dir,
            "-live",
            "-vram-gb", str(vram_gb),
            "-host-ram-gb", str(host_ram_gb),
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    for _ in range(30):
        try:
            urllib.request.urlopen(health_url, timeout=2).read()
            log(f"BookStudio READY on http://{listen}")
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"BookStudio failed to start on http://{listen}; see {log_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Resumable BookStudio L4/A100 foreground batch runner")
    ap.add_argument("--data", required=True, help="BookStudio data directory containing <project>/project.json")
    ap.add_argument("--project", required=True, help="Project ID inside --data")
    ap.add_argument("--binary", default="/content/bookstudio", help="Path to compiled bookstudio binary")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188", help="Live ComfyUI URL")
    ap.add_argument("--comfy-log", default="/content/comfy_h3.log", help="ComfyUI log path for heartbeat progress")
    ap.add_argument("--listen", default="127.0.0.1:8090", help="BookStudio HTTP listen address")
    ap.add_argument("--vram-gb", type=float, default=24.0)
    ap.add_argument("--host-ram-gb", type=float, default=53.0)
    ap.add_argument("--shots", default="", help="Optional comma-separated subset of shot IDs to render (forces re-render)")
    ap.add_argument("--shot-1-gate", action="store_true", help="Render only the first pending shot and exit for inspection")
    ap.add_argument("--force", action="store_true", help="Re-render shots even if an approved MP4 already exists on disk")
    ap.add_argument("--clear-prompts", action="store_true", help="Clear cached director_prompt on target shots before rendering")
    ap.add_argument("--no-upload", action="store_true", help="Skip tmpfiles.org clip uploads")
    args = ap.parse_args()

    # 1. Verify ComfyUI worker is live
    urllib.request.urlopen(f"{args.comfy_url.rstrip('/')}/system_stats", timeout=5).read()
    log(f"ComfyUI ALIVE on {args.comfy_url}")

    proj_dir = os.path.join(args.data, args.project)
    pj_path = os.path.join(proj_dir, "project.json")
    if not os.path.isfile(pj_path):
        raise FileNotFoundError(f"Missing project.json at {pj_path}")

    # 2. Pre-render gate check before spending GPU compute
    gate = subprocess.run(
        [args.binary, "-data", args.data, "-pre-render-gate", args.project],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if gate.returncode != 0:
        log(f"PRE-RENDER GATE FAILED:\n{gate.stdout}")
        return gate.returncode
    log("Pre-render gate PASSED (0 blocking continuity errors)")

    with open(pj_path) as f:
        pj = json.load(f)

    explicit = [s.strip() for s in args.shots.split(",") if s.strip()]
    explicit_set = set(explicit)

    ordered_shots = []
    for ch in pj.get("chapters", []):
        for sc in ch.get("scenes", []):
            for sh in sc.get("shots", []):
                ordered_shots.append(sh)

    targets = []
    for sh in ordered_shots:
        sid = sh["id"]
        if explicit_set and sid not in explicit_set:
            continue
        if not explicit_set and not args.force:
            sel = sh.get("selected_attempt_id", "")
            atts = sh.get("attempts") or []
            att = next((a for a in atts if a.get("id") == sel), atts[-1] if atts else None)
            if att and att.get("video_path"):
                mp4_abs = os.path.join(proj_dir, att["video_path"])
                if os.path.isfile(mp4_abs) and os.path.getsize(mp4_abs) > 50_000:
                    log(f"SKIP {sid} (already rendered: {att['video_path']}, {os.path.getsize(mp4_abs)/1e6:.2f} MB)")
                    continue
        targets.append(sid)

    if args.shot_1_gate and len(targets) > 1:
        targets = targets[:1]

    if not targets:
        log("All target shots are already rendered on disk.")
        return 0

    if args.clear_prompts:
        tset = set(targets)
        for sh in ordered_shots:
            if sh["id"] in tset:
                sh["director_prompt"] = ""
        with open(pj_path, "w") as f:
            json.dump(pj, f, indent=2)
        log(f"Cleared director_prompt on {len(targets)} target shots")

    ensure_bookstudio_server(
        args.binary, args.data, args.comfy_url, args.listen, args.vram_gb, args.host_ram_gb,
        os.path.join(args.data, f"{args.project}_server.log"),
    )

    manifest = {}
    for idx, sid in enumerate(targets, start=1):
        log(f"=== [{idx}/{len(targets)}] RENDERING {sid} ===")
        t_s = time.time()
        stop_hb = threading.Event()

        def hb(s: str = sid, ts: float = t_s) -> None:
            while not stop_hb.wait(60):
                log(f"[HB] {s} ({(time.time() - ts) / 60.0:.1f}m) | {comfy_last_progress(args.comfy_log)}")

        th = threading.Thread(target=hb, daemon=True)
        th.start()
        try:
            req = urllib.request.Request(
                f"http://{args.listen}/api/projects/{args.project}/shots/{sid}/regenerate",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5400) as resp:
                proj = json.loads(resp.read().decode())
        finally:
            stop_hb.set()

        dt = (time.time() - t_s) / 60.0
        for ch in proj.get("chapters", []):
            for sc in ch.get("scenes", []):
                for sh in sc.get("shots", []):
                    if sh["id"] == sid:
                        att = sh["attempts"][-1]
                        mp4 = os.path.join(proj_dir, att["video_path"])
                        probe = subprocess.check_output(
                            [
                                "ffprobe", "-v", "error",
                                "-show_entries", "stream=codec_type,width,height,nb_frames,duration,sample_rate",
                                "-of", "compact", mp4,
                            ],
                            text=True,
                        ).strip().replace("\n", " | ")
                        ov = att.get("guide_overlap_frames", 0)
                        log(f"DONE [{idx}/{len(targets)}] {sid} in {dt:.1f}m ({os.path.getsize(mp4)/1e6:.2f} MB) | ov={ov}f | {probe}")
                        page_u = "" if args.no_upload else upload_tmpfiles(mp4)
                        manifest[sid] = {"video_path": att["video_path"], "guide_overlap_frames": ov, "url": page_u}
                        if page_u:
                            log(f"CLIP_PAGE {sid}: {page_u}")
                        break

    proj_url = "" if args.no_upload else upload_tmpfiles(pj_path)
    if proj_url:
        log(f"PROJECT_JSON_PAGE: {proj_url}")
    manifest_path = os.path.join(proj_dir, "batch_urls.json")
    with open(manifest_path, "w") as f:
        json.dump({"project_json": proj_url, "clips": manifest}, f, indent=2)
    log(f"=== BATCH COMPLETE ({len(targets)} clips rendered; manifest -> {manifest_path}) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
