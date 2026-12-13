#!/usr/bin/env python3
"""Live Colab L4 v3 validation: 2x longer (~15s) continuous takes with LAST-HALF (7.3s / 175f)
video+audio latent seeding + MiniMaxH3ContextWindows rolling half-window carry.

Merges Act I Scene 1 (4 beats) into TWO continuous ~15s takes (~30s unbroken one-take):
  - ch1-sc1-long01 (15.0s / 362f): Mr. White's storm remark + Herbert's checkmate move
  - ch1-sc1-long02 (15.0s net + 7.29s / 175f last-half latent seed = 532f / 22.17s):
    Mrs. White hears the gate & Morris + Mr. White rises and walks to the parlour door

Reuses the verified 6/6 v2 multi-view Character Turnaround Cards & 2x2 Parlour Grid
from proj-20261213-064443-cc2893 so identity stays 100% locked apples-to-apples.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_act1_l4 as base

V3_PID_FILE = Path("/content/act1_v3_long_pid.txt")
SRC_SCREENPLAY = Path("/content/overgo/internal/bookstudio/examples/monkeys_paw_full_screenplay.json")


def build_v3_scene1_screenplay(full: dict) -> dict:
    chars = [c for c in full["characters"] if c["id"] in ("char-mr-white", "char-herbert", "char-mrs-white")]
    locs = [l for l in full["locations"] if l["id"] in ("loc-parlour-night",)]
    sc0 = full["chapters"][0]["scenes"][0]
    scene_state = sc0.get("state") or {}
    set_layout = sc0.get("set_layout") or {}

    shots = [
        {
            "id": "ch1-sc1-long01",
            "index": 1,
            "mode": "t2v",
            "transition_in": "dissolve",
            "transition_out": "continuous_latent",
            "target_seconds": 15.0,
            "character_ids": ["char-mr-white", "char-herbert"],
            "background_character_ids": ["char-mrs-white"],
            "speaker_id": "char-mr-white",
            "asset_refs": ["@mr_white", "@herbert", "@mrs_white", "@parlour_night"],
            "dialog_text": (
                "Hark at the wind! That is the worst of living so far out. "
                "Mate! Look at the board, Father — you never saw the knight coming!"
            ),
            "vocal_direction": (
                "0-7s: Mr. White speaks in a warm gravelly 60-year-old British baritone glancing toward the storm window; "
                "7-15s: Herbert replies in a bright witty 24-year-old British tenor with warm amused triumph as he taps his chess knight down."
            ),
            "soundscape": (
                "roaring Victorian coal fire crackling steadily, fierce winter storm wind and rain lashing leaded glass outside, "
                "crisp wooden tap of a chess knight placed on mahogany board, soft click of wooden knitting needles"
            ),
            "visual_prompt": (
                "1902 Victorian parlour lit STRICTLY by warm amber coal hearth firelight and twin brass wall sconces — "
                "strictly NO modern ceiling fixtures, NO recessed overhead lights. "
                "In ONE unbroken 15-second continuous take across the wooden chessboard (Mr. White on screen-left in brown herringbone tweed "
                "and burgundy waistcoat, Herbert on screen-right in charcoal waistcoat and dark silk cravat, Mrs. White clearly visible knitting "
                "in her floral wingback armchair beside the roaring coal hearth in her forest-green wool dress, white lace collar, and dark knitted shawl): "
                "first Mr. White frowns down at his trapped white king, glances ruefully toward the rain-lashed blue leaded window, and speaks about the wind; "
                "then without any cut, Herbert leans forward from screen-right, places his wooden chess knight cleanly onto the winning square with a crisp tap, "
                "and grins warmly across the board at Mr. White, who lifts his eyebrows in affectionate resigned defeat while Mrs. White smiles softly by the fire. "
                "Room positions: Mrs. White seated in floral armchair beside the hearth; Mr. White seated screen-left of chess table facing right; "
                "Herbert seated screen-right of chess table facing left; mahogany parlour door far-right; exactly three people in the room."
            ),
            "camera": (
                "Unbroken eye-level 15-second medium two-shot across the wooden chessboard with a very slow, steady dolly-in keeping Mr. White screen-left, "
                "Herbert screen-right, and Mrs. White knitting beside the hearth visible in background; zero cuts, zero axis flips."
            ),
            "action_beats": [
                "0-6s: Mr. White studies his trapped king, glances ruefully toward the stormy leaded window, and remarks on the wind",
                "6-11s: Herbert leans forward from screen-right and places his wooden chess knight decisively onto the winning square",
                "11-15s: Herbert grins warmly declaring checkmate while Mr. White lifts his eyebrows in amused defeat and Mrs. White smiles from her hearth armchair",
            ],
            "entry_state": "Mr. White left and Herbert right seated across the wooden chessboard in the warm firelit parlour; Mrs. White knitting in her floral hearth armchair.",
            "exit_state": "Herbert leaning warmly over the checkmated chessboard grinning at Mr. White on screen-left; Mrs. White seated in her floral armchair beside the roaring coal hearth holding her wooden knitting needles.",
            "seed": 7101,
        },
        {
            "id": "ch1-sc1-long02",
            "index": 2,
            "mode": "continue",
            "parent_shot_id": "ch1-sc1-long01",
            "transition_in": "continuous_latent",
            "transition_out": "match_cut",
            "target_seconds": 15.0,
            "character_ids": ["char-mrs-white", "char-mr-white"],
            "background_character_ids": ["char-herbert"],
            "speaker_id": "char-mrs-white",
            "asset_refs": ["@mrs_white", "@mr_white", "@herbert", "@parlour_night"],
            "dialog_text": (
                "Never mind, dear, perhaps you will win the next one. Listen — there is the gate! Sergeant-Major Morris at last. "
                "Come in out of that storm, Morris — there is a warm fire waiting!"
            ),
            "vocal_direction": (
                "0-8s: Mrs. White speaks in a gentle crisp 58-year-old English matron voice shifting from warm amusement to attentive alertness as the garden gate clangs outside; "
                "8-15s: Mr. White calls out warmly in his gravelly 60-year-old British baritone as he rises and crosses to the front door."
            ),
            "soundscape": (
                "crackling coal hearth, wooden knitting needles clicking then pausing, iron garden gate clanging in the howling storm wind outside, "
                "heavy wet boots crunching on gravel path, wooden chair sliding back on rug, firm footsteps crossing floorboards to brass doorknob"
            ),
            "visual_prompt": (
                "1902 Victorian parlour lit STRICTLY by warm amber coal hearth firelight and twin brass wall sconces — "
                "eye-level framing, strictly NO modern recessed ceiling lights, NO overhead electric fixtures. "
                "Continuing SEAMLESSLY without any cut from the exact ending motion, camera angle, and lighting of the previous take: "
                "first Mrs. White looks warmly from her floral wingback armchair beside the roaring hearth toward Mr. White with comforting amusement, "
                "then stills her wooden knitting needles as heavy boots crunch up the gravel path outside and turns intently toward the dark paneled mahogany "
                "parlour door on far-right; then smoothly tracking at eye-level, Mr. White pushes back his chair, rises briskly from the left side of the chessboard, "
                "and walks steadily across the warm firelit parlour to the mahogany front door on screen-right, placing his hand on the brass doorknob to welcome Morris, "
                "while Herbert remains seated at the wooden chessboard smiling expectantly and Mrs. White stays seated in her floral hearth armchair. "
                "Room positions: Mrs. White seated in floral armchair beside hearth; Herbert seated at chess table; Mr. White rising from chess table and walking to far-right mahogany parlour door; exactly three people in the room."
            ),
            "camera": (
                "Unbroken eye-level 15-second continuous glide panning smoothly from the chessboard to Mrs. White in her floral hearth armchair turning toward the door, "
                "then gliding effortlessly with Mr. White as he rises and crosses to the far-right mahogany parlour door while Herbert stays at the chessboard and Mrs. White stays by the hearth; "
                "do NOT tilt up to the ceiling; zero cuts."
            ),
            "action_beats": [
                "0-5s: Continuing seamlessly from the checkmate, Mrs. White smiles warmly from her floral hearth armchair comforting Mr. White",
                "5-9s: Heavy boots crunch outside; Mrs. White stills her knitting needles and turns attentively toward the mahogany parlour door",
                "9-15s: Mr. White rises briskly from his chess chair and walks to the far-right mahogany door reaching for the brass doorknob while Herbert smiles from the chessboard",
            ],
            "entry_state": "Herbert leaning warmly over the checkmated chessboard grinning at Mr. White on screen-left; Mrs. White seated in her floral armchair beside the roaring coal hearth holding her wooden knitting needles.",
            "exit_state": "Mr. White standing at the far-right mahogany parlour door with hand on brass doorknob; Herbert seated expectantly at the chessboard; Mrs. White seated in her floral hearth armchair.",
            "seed": 7102,
        },
    ]

    return {
        "characters": chars,
        "locations": locs,
        "chapters": [
            {
                "id": "ch1",
                "index": 1,
                "title": "Part I — Scene 1 (v3 2x Longer Half-Overlap Continuous Test)",
                "summary": "Two 15-second continuous takes covering all of Scene 1 with 7.29s (175f) last-half video+audio latent seeding.",
                "scenes": [
                    {
                        "id": "ch1-sc1",
                        "index": 1,
                        "title": sc0.get("title", "The Chess Game and the Storm"),
                        "location_id": "loc-parlour-night",
                        "time_of_day": sc0.get("time_of_day", "stormy winter night"),
                        "mood": sc0.get("mood", "warm domestic intimacy under howling storm"),
                        "lighting_key": sc0.get("lighting_key", "warm_coal_hearth_vs_blue_storm_window"),
                        "state": scene_state,
                        "set_layout": set_layout,
                        "shots": shots,
                    }
                ],
            }
        ],
    }


def reuse_verified_v2_assets(dst_pid: str):
    if not base.PID_FILE.exists():
        return False
    src_pid = base.PID_FILE.read_text().strip()
    src_pdir = base.DATA_DIR / src_pid
    dst_pdir = base.DATA_DIR / dst_pid
    src_assets = src_pdir / "assets"
    if not src_assets.is_dir():
        return False
    src_proj = json.loads((src_pdir / "project.json").read_text())
    dst_proj = json.loads((dst_pdir / "project.json").read_text())
    dst_assets = dst_pdir / "assets"
    dst_assets.mkdir(parents=True, exist_ok=True)

    src_chars = {c["id"]: c for c in src_proj.get("characters", [])}
    src_locs = {l["id"]: l for l in src_proj.get("locations", [])}

    for c in dst_proj.get("characters", []):
        sc = src_chars.get(c["id"])
        if not sc:
            continue
        for k in ("turnaround_sheet_path", "face_image_path", "body_image_path"):
            rel = sc.get(k) or ""
            if rel and (src_pdir / rel).exists():
                shutil.copy2(src_pdir / rel, dst_pdir / rel)
                c[k] = rel
        c["consistency_pass"] = True
        c["consistency_note"] = f"Reused verified v2 turnaround card from {src_pid}"

    for l in dst_proj.get("locations", []):
        sl = src_locs.get(l["id"])
        if not sl:
            continue
        for k in ("grid_sheet_path", "image_path", "reverse_image_path"):
            rel = sl.get(k) or ""
            if rel and (src_pdir / rel).exists():
                shutil.copy2(src_pdir / rel, dst_pdir / rel)
                l[k] = rel
        l["consistency_pass"] = True
        l["consistency_note"] = f"Reused verified v2 2x2 grid from {src_pid}"

    dst_proj.setdefault("stage_status", {})["assets"] = {
        "status": "completed",
        "completed": len(dst_proj.get("characters", [])) + len(dst_proj.get("locations", [])),
        "total": len(dst_proj.get("characters", [])) + len(dst_proj.get("locations", [])),
        "note": f"Reused verified v2 multi-view cards from {src_pid}",
    }
    (dst_pdir / "project.json").write_text(json.dumps(dst_proj, indent=2))
    print(f"[v3-init] reused verified v2 turnaround cards & 2x2 parlour grid from {src_pid}", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refine-width", type=int, default=1280)
    ap.add_argument("--refine-height", type=int, default=704)
    ap.add_argument("--overlap-ratio", type=float, default=0.50)
    args = ap.parse_args()

    # Ensure fresh bookstudio binary (0240292f6+) is running on :8090
    subprocess.run(["pkill", "-f", "/content/bin/bookstudio"], check=False)
    time.sleep(1.5)
    base.ensure_bookstudio()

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
        "refine_width": args.refine_width,
        "refine_height": args.refine_height,
        "use_sparse_attention": True,
        "continuation_overlap_ratio": args.overlap_ratio,
        "context_window_frames": 362,
    }
    p = base.api(
        base.BOOKSTUDIO_URL,
        "POST",
        "/api/projects",
        {"title": "The Monkey's Paw — Scene 1 v3 (2x Longer + Last-Half Latent Seed)", "book_text": "W.W. Jacobs (1902) Part I Scene 1", "config": cfg},
    )
    pid = p["id"]
    V3_PID_FILE.write_text(pid)
    full = json.loads(SRC_SCREENPLAY.read_text())
    sp = build_v3_scene1_screenplay(full)
    imp = base.api(base.BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/import-screenplan", {"screenplan": sp})
    tr = base.api(base.BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/table-read", {})
    print(
        f"[v3-init] created {pid}: shots={imp['continuity']['total_shots']} dur={imp['continuity']['total_duration_sec']:.1f}s "
        f"table_read_pass={tr['pass']} err={tr['error_count']} warn={tr['warning_count']}",
        flush=True,
    )
    if not reuse_verified_v2_assets(pid):
        base.start_comfy()
        base.run_until_stage_done(pid, "assets")
        base.stop_comfy()

    # 1. Direct both 15s takes via 100% GPU-resident Swift-Qwen4
    base.start_qwen()
    for sid in ("ch1-sc1-long01", "ch1-sc1-long02"):
        ts = time.time()
        base.api(base.BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/direct", {}, timeout=240)
        print(f"[v3-direct] {sid} directed in {time.time()-ts:.1f}s", flush=True)
    base.stop_qwen()

    # 2. Render Take 1 (362f = 15.08s -> extracts 175f = 7.29s last-half tail MP4!)
    #    then Take 2 (532f = 22.17s anchored on Take 1's 175f last-half MP4 + MiniMaxH3ContextWindows!)
    base.start_comfy()
    base.run_until_stage_done(pid, "video_render")
    base.stop_comfy()

    # Inspect rendered attempts & tail manifests
    pdir = base.DATA_DIR / pid
    proj = json.loads((pdir / "project.json").read_text())
    for sh in proj["chapters"][0]["scenes"][0]["shots"]:
        att = (sh.get("attempts") or [{}])[-1]
        print(
            f"[v3-rendered] {sh['id']}: attempt={att.get('id')} cont={att.get('continuation_mode')} "
            f"guide_overlap_frames={att.get('guide_overlap_frames')} notes={att.get('qa_notes')}",
            flush=True,
        )

    # 3. GPU-resident Swift-Qwen4 VLM review on both 15s takes
    base.start_qwen()
    summary = []
    for sid in ("ch1-sc1-long01", "ch1-sc1-long02"):
        ts = time.time()
        upd = base.api(base.BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/review", {}, timeout=240)
        sh = next(s for ch in upd["chapters"] for sc in ch["scenes"] for s in sc["shots"] if s["id"] == sid)
        rev = sh.get("review") or {}
        row = {
            "shot_id": sid,
            "selected_attempt_id": sh.get("selected_attempt_id"),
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
            f"[v3-review] {sid}: pass={row['pass']} overall={row['overall']} "
            f"(char={row['char']} set={row['set']} act={row['act']}) in {row['sec']}s",
            flush=True,
        )
    (pdir / "v3_review_summary.json").write_text(json.dumps(summary, indent=2))
    base.stop_qwen()

    # 4. Package both MP4s + last_frame PNGs + tail.json + project.json + review (<45 MB)
    out = "/content/act1_v3_long_scene1.tar.gz"
    subprocess.run(
        [
            "tar",
            "-czf",
            out,
            "--exclude=*.safetensors",
            "--exclude=*_tail_*.png",
            "--exclude=*_tail_audio.wav",
            "--exclude=*_tail_clip_*.mp4",
            "-C",
            str(base.DATA_DIR),
            f"{pid}/video",
            f"{pid}/project.json",
            f"{pid}/v3_review_summary.json",
        ],
        check=True,
    )
    print(f"[v3] DONE! Packaged {out} ({os.path.getsize(out)/(1024*1024):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
