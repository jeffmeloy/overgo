#!/usr/bin/env python3
"""Full 3-Act W.W. Jacobs 'The Monkey's Paw' v3 Cinema Production Driver (Colab L4).

Two-Pass Continuous Master Screenplay -> Hardware-Adaptive Clip Compiler -> Official H3 Grammar:
  1. Loads internal/bookstudio/examples/monkeys_paw_v3_master.json (5 cast, 4 sets, 1 prop, 7 scenes,
     positive-only SceneWorld bibles + sequential StoryBeats).
  2. Compiles continuous scenes for Colab L4 (362f = 15.08s window, 175f = 7.29s last-half overlap,
     native 1344x768 Stage-2 refine) via POST /api/projects/{id}/compile-clips.
  3. Reuses verified 6/6 Act I multi-view cards from proj-20261213-064443-cc2893 and generates ONLY
     the 4 new Act II/III cards (@stranger 16:9 turnaround, @parlour_morning, @bedroom_stairs, @hallway_door 2x2 grids).
  4. Stage-isolated directing (100% GPU-resident Swift-Qwen4-35B-A3B-LiberShift) -> rendering
     (ComfyUI PRISM_DMAD_PDMD_int8, 1344x768, LoadVideo->MiniMaxH3AddGuide 175f last-half seed) ->
     GPU-resident Swift-Qwen4 VLM review -> Final 3-Act Master movie + SRT!
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_act1_l4 as base

V3_FULL_PID_FILE = Path("/content/monkeys_paw_full_v3_pid.txt")
MASTER_SP_PATH = Path("/content/overgo/internal/bookstudio/examples/monkeys_paw_v3_master.json")


def get_full_pid() -> str:
    if not V3_FULL_PID_FILE.exists():
        raise RuntimeError("No /content/monkeys_paw_full_v3_pid.txt; run --phases init first")
    return V3_FULL_PID_FILE.read_text().strip()


def reuse_verified_act1_cards(dst_pid: str) -> list[str]:
    """Copy already-verified Act I v2 multi-view cards into the new 3-Act project so only the 4 new Act II/III cards render."""
    reused = []
    if not base.PID_FILE.exists():
        return reused
    src_pid = base.PID_FILE.read_text().strip()
    src_pdir = base.DATA_DIR / src_pid
    dst_pdir = base.DATA_DIR / dst_pid
    if not (src_pdir / "assets").is_dir():
        return reused
    src_proj = json.loads((src_pdir / "project.json").read_text())
    dst_proj = json.loads((dst_pdir / "project.json").read_text())
    (dst_pdir / "assets").mkdir(parents=True, exist_ok=True)

    src_chars = {c["id"]: c for c in src_proj.get("characters", [])}
    src_locs = {l["id"]: l for l in src_proj.get("locations", [])}

    for c in dst_proj.get("characters", []):
        sc = src_chars.get(c["id"])
        if not sc:
            continue
        copied = False
        for k in ("turnaround_sheet_path", "face_image_path", "body_image_path"):
            rel = sc.get(k) or ""
            if rel and (src_pdir / rel).exists():
                shutil.copy2(src_pdir / rel, dst_pdir / rel)
                c[k] = rel
                copied = True
        if copied:
            c["consistency_pass"] = True
            c["consistency_note"] = f"Reused verified v2 studio turnaround card from {src_pid}"
            reused.append(c["id"])

    for l in dst_proj.get("locations", []):
        sl = src_locs.get(l["id"])
        if not sl:
            continue
        copied = False
        for k in ("grid_sheet_path", "image_path", "reverse_image_path"):
            rel = sl.get(k) or ""
            if rel and (src_pdir / rel).exists():
                shutil.copy2(src_pdir / rel, dst_pdir / rel)
                l[k] = rel
                copied = True
        if copied:
            l["consistency_pass"] = True
            l["consistency_note"] = f"Reused verified v2 reference card from {src_pid}"
            reused.append(l["id"])

    (dst_pdir / "project.json").write_text(json.dumps(dst_proj, indent=2))
    print(f"[full-init] reused {len(reused)} verified Act I cards from {src_pid}: {reused}", flush=True)
    return reused


def phase_init(refine_w: int, refine_h: int):
    subprocess.run(["pkill", "-f", "/content/bin/bookstudio"], check=False)
    time.sleep(1.5)
    base.ensure_bookstudio()
    if V3_FULL_PID_FILE.exists():
        pid = V3_FULL_PID_FILE.read_text().strip()
        try:
            p = base.api(base.BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
            print(f"[full-init] reusing existing 3-Act project {pid} ({p['title']})", flush=True)
            return
        except Exception:
            pass

    cfg = {
        "overgo_url": base.QWEN_URL,
        "comfy_url": base.COMFY_URL,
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
        "image_model": "flux-krea-dev",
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
        "refine_width": refine_w,
        "refine_height": refine_h,
        "use_sparse_attention": True,
        "continuation_overlap_ratio": 0.50,
        "context_window_frames": 362,
    }
    p = base.api(
        base.BOOKSTUDIO_URL,
        "POST",
        "/api/projects",
        {"title": "The Monkey's Paw — Complete 3-Act Cinema v3 (15s Half-Overlap)", "book_text": "W.W. Jacobs (1902) Complete 3-Act Continuous Master", "config": cfg},
    )
    pid = p["id"]
    V3_FULL_PID_FILE.write_text(pid)

    sp = json.loads(MASTER_SP_PATH.read_text())
    base.api(base.BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/import-screenplan", {"screenplan": sp})
    comp = base.api(
        base.BOOKSTUDIO_URL,
        "POST",
        f"/api/projects/{pid}/compile-clips",
        {"vram_budget_gb": 24.0, "continuation_overlap_ratio": 0.50},
    )
    cr = comp["compile"]
    tr = comp["table_read"]
    print(
        f"[full-init] created {pid}: beats={cr['total_beats']} -> compiled_clips={cr['compiled_clips']} "
        f"continuous_joins={cr['continuous_joins']} dur={cr['total_duration_sec']:.1f}s "
        f"overlap={cr['overlap_frames']}f ({cr['overlap_sec']}s) table_read_pass={tr['pass']} err={tr['error_count']} warn={tr['warning_count']}",
        flush=True,
    )
    for sb in cr.get("scene_breakdown") or []:
        print(f"  scene {sb['scene_id']}: {sb['beats_in']} beats -> {sb['clips_out']} clips ({sb['duration_sec']:.1f}s) {sb['clip_ids']}", flush=True)
    reuse_verified_act1_cards(pid)


def phase_assets(fresh_cards: bool = False):
    base.ensure_bookstudio()
    base.start_comfy()
    pid = get_full_pid()
    pdir = base.DATA_DIR / pid
    if fresh_cards:
        pjson = pdir / "project.json"
        proj = json.loads(pjson.read_text())
        proj["config"]["image_model"] = "flux-krea-dev"
        for c in proj.get("characters", []):
            c["turnaround_sheet_path"] = ""
            c["face_image_path"] = ""
            c["body_image_path"] = ""
            c["consistency_pass"] = False
            c["consistency_note"] = ""
        for l in proj.get("locations", []):
            l["grid_sheet_path"] = ""
            l["image_path"] = ""
            l["reverse_image_path"] = ""
            l["consistency_pass"] = False
            l["consistency_note"] = ""
        # Reset any earlier rendered attempts so renders use the new Krea+Kontext cards.
        for ch in proj.get("chapters", []):
            for sc in ch.get("scenes", []):
                for sh in sc.get("shots", []):
                    sh["selected_attempt_id"] = ""
                    sh["attempts"] = []
                    sh["latent_tail_path"] = ""
                    sh["review"] = None
        if "stage_status" in proj and "assets" in proj["stage_status"]:
            proj["stage_status"]["assets"] = {"status": "idle"}
        if (pdir / "assets").is_dir():
            for old_png in (pdir / "assets").glob("*.png"):
                old_png.unlink()
        pjson.write_text(json.dumps(proj, indent=2))
        print(f"[full-assets] cleared old card paths & renders on {pid} for fresh FLUX.1-Krea + Kontext cards", flush=True)
    base.run_until_stage_done(pid, "assets")
    base.stop_comfy()
    out = "/content/v3_full_krea_cards.tar.gz"
    subprocess.run(["tar", "-czf", out, "-C", str(base.DATA_DIR), f"{pid}/assets", f"{pid}/project.json"], check=True)
    print(f"[full-assets] packaged all 10 Krea+Kontext cards -> {out} ({os.path.getsize(out)/(1024*1024):.1f} MB)", flush=True)


def iter_shots_for_acts(proj: dict, acts: list[int]) -> list[tuple[int, dict]]:
    out = []
    for ch in proj.get("chapters", []):
        if acts and ch.get("index") not in acts:
            continue
        for sc in ch.get("scenes", []):
            for sh in sc.get("shots", []):
                out.append((ch.get("index", 1), sh))
    return out


def phase_direct(acts: list[int], force: bool = False):
    base.ensure_bookstudio()
    base.start_qwen()
    pid = get_full_pid()
    pdir = base.DATA_DIR / pid
    state_path = pdir / "live_directed_shots.json"
    directed_set = set(json.loads(state_path.read_text())) if (state_path.exists() and not force) else set()
    p = base.api(base.BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
    items = iter_shots_for_acts(p, acts)
    t0 = time.time()
    for idx, (_, sh) in enumerate(items, 1):
        sid = sh["id"]
        if sid in directed_set:
            print(f"[full-direct {idx}/{len(items)}] {sid} already live-directed by Qwen4 (skip)", flush=True)
            continue
        ts = time.time()
        upd = base.api(base.BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/direct", {}, timeout=240)
        new_sh = next(s for ch in upd["chapters"] for sc in ch["scenes"] for s in sc["shots"] if s["id"] == sid)
        val = new_sh.get("director_validation") or {}
        directed_set.add(sid)
        state_path.write_text(json.dumps(sorted(directed_set), indent=2))
        print(
            f"[full-direct {idx}/{len(items)}] {sid} live-directed via official H3 grammar "
            f"[{val.get('status', 'ok')}] in {time.time()-ts:.1f}s",
            flush=True,
        )
    print(f"[full-direct] DONE ({len(items)} clips, {len(directed_set)} total live-directed) in {time.time()-t0:.1f}s", flush=True)
    polish_directed_prompts(pid)
    base.stop_qwen()


def polish_directed_prompts(pid: str):
    """Ensure multi-speaker compiled clips use explicit alternating (S1)/(S2) <d> turns and clean prompt hygiene."""
    import re
    pjson = base.DATA_DIR / pid / "project.json"
    proj = json.loads(pjson.read_text())
    changed = 0
    for ch in proj.get("chapters", []):
        for sc in ch.get("scenes", []):
            for sh in sc.get("shots", []):
                dp = sh.get("director_prompt") or ""
                if not dp:
                    continue
                orig = dp
                # Fix any validator auto-insert splice typo right before overall_soundscape
                dp = dp.replace("overall_s <Subject ", "<Subject ")
                sid = sh.get("id", "")
                if sid == "ch1-sc1-sh01":
                    # Never show the monkey's paw before Morris arrives in Scene 2.
                    dp = re.sub(r"[^.\n]*mummified[^.\n]*paw[^.\n]*\.\s*", "", dp, flags=re.I)
                    dp = re.sub(r"[^.\n]*leathery paw[^.\n]*\.\s*", "", dp, flags=re.I)
                    # Split merged two-speaker <d> block into explicit (S1) Mr. White + (S2) Herbert turns.
                    dp = re.sub(
                        r"<d>\[English\]\s*Hark at the wind! That is the worst of living so far out\.\s*Mate! Look at the board, Father[^<]*</d>",
                        "<d>[English] Hark at the wind! That is the worst of living so far out.</d> <Subject 2> (S2), Herbert White with a bright witty 24-year-old British tenor, grins and replies: <d>[English] Mate! Look at the board, Father, you never saw the knight coming!</d>",
                        dp,
                    )
                elif sid == "ch1-sc3-sh01":
                    dp = re.sub(
                        r"<d>\[English\]\s*Well, wish for two hundred pounds, then! That will just pay off the house\.\s*I wish for two hundred pounds\.[^<]*</d>",
                        "<d>[English] Well, wish for two hundred pounds, then! That will just pay off the house.</d> <Subject 2> (S2), Mr. White with a 60-year-old British baritone starting solemn and breaking into gasping terror, raises the withered paw and says: <d>[English] I wish for two hundred pounds. It moved! As I wished, it twisted in my hand like a snake!</d>",
                        dp,
                    )
                elif sid == "ch2-sc2-sh01":
                    dp = re.sub(
                        r"<d>\[English\]\s*I was asked to call\. I come from Maw and Meggins\.\s*Is anything the matter\?[^<]*</d>",
                        "<d>[English] I was asked to call. I come from Maw and Meggins.</d> <Subject 3> (S2), Mrs. White with a breathless 58-year-old English matron voice rising in maternal terror, gasps: <d>[English] Is anything the matter? Has anything happened to Herbert? What is it?</d>",
                        dp,
                    )
                # Ensure any single-speaker <d> block has an explicit (S1) speaker anchor.
                if "<d>" in dp and "(S1)" not in dp and "(S2)" not in dp:
                    dp = dp.replace("<d>", "<Subject 1> (S1) says: <d>", 1)
                if dp != orig:
                    sh["director_prompt"] = dp
                    changed += 1
    if changed:
        pjson.write_text(json.dumps(proj, indent=2))
    print(f"[full-direct] post-direct multi-speaker & hygiene polish updated {changed} clip(s)", flush=True)


def phase_render(acts: list[int]):
    base.ensure_bookstudio()
    base.start_comfy()
    pid = get_full_pid()
    p = base.api(base.BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
    items = iter_shots_for_acts(p, acts)
    for idx, (act_idx, sh) in enumerate(items, 1):
        sid = sh["id"]
        if sh.get("selected_attempt_id"):
            print(f"[full-render {idx}/{len(items)}] {sid} already rendered ({sh['selected_attempt_id']}, skip)", flush=True)
            continue
        base.start_comfy()
        ts = time.time()
        print(f"[full-render {idx}/{len(items)}] Act {act_idx} :: {sid} (mode={sh.get('mode')}, target={sh.get('target_seconds')}s)...", flush=True)
        upd = base.api(
            base.BOOKSTUDIO_URL,
            "POST",
            f"/api/projects/{pid}/shots/{sid}/regenerate",
            {"edit_instruction": "", "seed": int(sh.get("seed") or (7000 + idx * 17))},
            timeout=3600,
        )
        new_sh = next(s for ch in upd["chapters"] for sc in ch["scenes"] for s in sc["shots"] if s["id"] == sid)
        att = (new_sh.get("attempts") or [{}])[-1]
        print(
            f"[full-render {idx}/{len(items)}] {sid} COMPLETED in {time.time()-ts:.1f}s -> "
            f"{att.get('id')} overlap={att.get('guide_overlap_frames')}f notes={att.get('qa_notes')}",
            flush=True,
        )
        # Drop cached host/GPU tensors between shots so swapless 52 GiB hosts never accumulate RAM across clips.
        try:
            base.api(base.COMFY_URL, "POST", "/free", {"unload_models": True, "free_memory": True}, timeout=30)
        except Exception:
            pass
    base.stop_comfy()


def phase_review(acts: list[int]):
    base.ensure_bookstudio()
    base.start_qwen()
    pid = get_full_pid()
    pdir = base.DATA_DIR / pid
    p = base.api(base.BOOKSTUDIO_URL, "GET", f"/api/projects/{pid}")
    items = iter_shots_for_acts(p, acts)
    sum_path = pdir / "full_v3_review_summary.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else []
    by_sid = {r["shot_id"]: r for r in summary}
    for idx, (_, sh) in enumerate(items, 1):
        sid = sh["id"]
        if not sh.get("selected_attempt_id"):
            continue
        ts = time.time()
        upd = base.api(base.BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/review", {}, timeout=240)
        new_sh = next(s for ch in upd["chapters"] for sc in ch["scenes"] for s in sc["shots"] if s["id"] == sid)
        rev = new_sh.get("review") or {}
        row = {
            "shot_id": sid,
            "selected_attempt_id": new_sh.get("selected_attempt_id"),
            "pass": rev.get("pass"),
            "overall": rev.get("overall_score"),
            "char": rev.get("character_score"),
            "set": rev.get("setting_score"),
            "act": rev.get("action_score"),
            "findings": rev.get("findings") or [],
            "sec": round(time.time() - ts, 1),
        }
        by_sid[sid] = row
        print(
            f"[full-review {idx}/{len(items)}] {sid}: pass={row['pass']} overall={row['overall']} "
            f"(char={row['char']} set={row['set']} act={row['act']}) in {row['sec']}s",
            flush=True,
        )
    ordered = [by_sid[sh["id"]] for _, sh in iter_shots_for_acts(p, []) if sh["id"] in by_sid]
    sum_path.write_text(json.dumps(ordered, indent=2))
    base.stop_qwen()


def fmt_srt(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def phase_composite(acts: list[int]):
    pid = get_full_pid()
    pdir = base.DATA_DIR / pid
    p = json.loads((pdir / "project.json").read_text())
    items = iter_shots_for_acts(p, acts)
    tag = "full" if not acts or len(acts) == 3 else "act" + "_".join(str(a) for a in acts)
    out_mp4 = pdir / f"monkeys_paw_v3_{tag}_1344x768.mp4"
    out_srt = pdir / f"monkeys_paw_v3_{tag}_1344x768.srt"
    w = int(p.get("config", {}).get("refine_width") or 1344)
    h = int(p.get("config", {}).get("refine_height") or 768)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        list_lines, srt_lines = [], []
        t_cur = 0.0
        seg_idx = 0
        for _, sh in items:
            sel_id = sh.get("selected_attempt_id") or ""
            att = next((a for a in (sh.get("attempts") or []) if a["id"] == sel_id), None)
            if not att or not att.get("video_path"):
                continue
            mp4 = pdir / att["video_path"]
            if not mp4.exists():
                continue
            is_cont = sh.get("mode") == "continue" and (sh.get("transition_in") or "") in ("", "continuous_latent")
            ov = int(att.get("guide_overlap_frames") or 0)
            trim_s = (ov / 24.0) if (is_cont and ov > 0) else 0.0
            seg = td / f"seg_{seg_idx:03d}.mp4"
            cmd = ["ffmpeg", "-y", "-v", "error"]
            if trim_s > 0:
                cmd += ["-ss", f"{trim_s:.4f}"]
            cmd += [
                "-i", str(mp4),
                "-vf", f"scale={w}:{h}:flags=lanczos,fps=24,format=yuv420p",
                "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-af", "aresample=48000,aformat=channel_layouts=stereo",
                "-c:a", "aac", "-b:a", "192k",
                str(seg),
            ]
            subprocess.run(cmd, check=True)
            dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(seg)], text=True).strip())
            list_lines.append(f"file '{seg}'")
            dlg = (sh.get("dialog_text") or "").strip()
            if dlg:
                srt_lines.append(f"{seg_idx+1}\n{fmt_srt(t_cur)} --> {fmt_srt(t_cur + max(0.3, dur - 0.1))}\n{dlg}\n")
            t_cur += dur
            seg_idx += 1

        if not list_lines:
            print("[full-composite] no rendered clips found yet", flush=True)
            return
        clist = td / "concat.txt"
        clist.write_text("\n".join(list_lines) + "\n")
        raw_cat = td / "raw.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(clist), "-c", "copy", str(raw_cat)], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", str(raw_cat),
            "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", "-movflags", "+faststart",
            str(out_mp4),
        ], check=True)
        out_srt.write_text("\n".join(srt_lines))
        print(f"[full-composite] READY {out_mp4} ({out_mp4.stat().st_size/(1024*1024):.1f} MB, {t_cur:.1f}s, {seg_idx} clips)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", required=True, choices=["init", "assets", "direct", "render", "review", "composite"])
    ap.add_argument("--acts", nargs="*", type=int, default=[])
    ap.add_argument("--refine-width", type=int, default=1344)
    ap.add_argument("--refine-height", type=int, default=768)
    ap.add_argument("--force-direct", action="store_true")
    ap.add_argument("--fresh-cards", action="store_true")
    args = ap.parse_args()
    for ph in args.phases:
        print(f"=== FULL V3 PHASE: {ph} (acts={args.acts or 'ALL'}) ===", flush=True)
        if ph == "init":
            phase_init(args.refine_width, args.refine_height)
        elif ph == "assets":
            phase_assets(fresh_cards=args.fresh_cards)
        elif ph == "direct":
            phase_direct(args.acts, force=args.force_direct)
        elif ph == "render":
            phase_render(args.acts)
        elif ph == "review":
            phase_review(args.acts)
        elif ph == "composite":
            phase_composite(args.acts)


if __name__ == "__main__":
    main()
