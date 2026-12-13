#!/usr/bin/env python3
"""Stage-batched Colab L4 surgical polish pass for flagged Act I v2 shots.

Applies targeted script edits -> 100% GPU-resident Swift-Qwen4 H3 re-directing ->
ComfyUI PRISM_DMAD_PDMD_int8 1600x896 continuous_latent re-renders (take-02) ->
GPU-resident Swift-Qwen4 VLM re-review, with zero VRAM contention.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_act1_l4 as base

POLISH_SPECS = [
    {
        "shot_id": "ch1-sc1-sh04",
        "seed": 5104,
        "visual_prompt": (
            "1902 Victorian parlour lit STRICTLY by warm amber coal hearth firelight and twin brass wall sconces — "
            "eye-level medium framing, strictly NO modern ceiling lights, NO recessed overhead fixtures, NO fluorescent lighting. "
            "Continuing smoothly from frame 0, Mr. White rises briskly from his chair on the left of the chessboard and steps steadily "
            "across the parlour toward the dark paneled mahogany front door on screen-right to greet Sergeant-Major Morris; "
            "Herbert remains seated at the right side of the chessboard smiling expectantly, and Mrs. White stays seated in her floral "
            "hearth armchair beside the glowing coal fire holding her wooden knitting needles. "
            "Room positions: Mrs. White seated in floral armchair beside hearth; Mr. White rising and walking from chess table toward far-right parlour door; "
            "Herbert seated at chess table; exactly three people in the room."
        ),
        "camera": (
            "Eye-level unbroken continuous medium tracking shot gliding horizontally from the chess table as Mr. White rises and walks toward "
            "the mahogany parlour door, keeping Herbert at the chessboard and Mrs. White in her floral hearth armchair visible in the warm firelit room; "
            "do NOT tilt up to the ceiling; zero cuts."
        ),
        "action_beats": [
            "Mr. White pushes back from his chess chair and rises briskly to his feet",
            "Mr. White walks steadily across the warm firelit parlour toward the mahogany door while speaking warmly",
            "Herbert watches expectantly from the chessboard and Mrs. White sets her knitting needles down in her hearth armchair",
        ],
    },
    {
        "shot_id": "ch1-sc2-sh05",
        "seed": 5205,
        "visual_prompt": (
            "1902 Victorian parlour lit solely by flickering amber coal firelight and cool blue storm light at the rain-streaked leaded window — "
            "EXACTLY FOUR distinct people in the room (Sergeant-Major Morris, Mr. White, Herbert White, Mrs. White — strictly NO duplicate faces, "
            "NO extra background figures, NO double Mrs. White). "
            "Continuing seamlessly from frame 0, Sergeant-Major Morris on screen-left beside the roaring coal hearth shudders and flings the small dried "
            "mummified monkey's paw toward the glowing coal flames; Mr. White darts forward urgently from center-left beside the chess table, lunges "
            "to the hearth edge, snatches the mummified paw cleanly from the firelight in his right hand, and clutches it against his brown herringbone "
            "tweed coat as Morris glares grimly; Herbert rises halfway at the right side of the chess table watching intently, and Mrs. White watches "
            "in alarmed silence from her floral armchair on the right. "
            "Room positions: Morris far-left by hearth; Mr. White center-left lunging to hearth edge and snatching paw; Herbert center-right by chessboard; "
            "Mrs. White seated in floral armchair on screen-right."
        ),
        "camera": (
            "Unbroken eye-level medium-wide two-shot gliding smoothly toward the glowing coal hearth as Morris flings the paw and Mr. White darts forward "
            "to snatch it back in his right hand, keeping Herbert and Mrs. White clearly placed on the right side of the parlour; zero cuts, no duplicate faces."
        ),
        "action_beats": [
            "With a grim shudder by the roaring coal fire, Morris flings the mummified monkey's paw toward the flames",
            "Mr. White darts forward urgently from center-left and snatches the dried paw cleanly from the hearth edge in his right hand",
            "Mr. White clutches the paw defensively while Morris warns him grimly and Herbert and Mrs. White react in shock",
        ],
    },
    {
        "shot_id": "ch1-sc2-sh06",
        "seed": 5206,
        "visual_prompt": (
            "1902 Victorian parlour lit by warm amber hearth firelight inside and cold blue rainy night storm outside the open front doorway — "
            "EXACTLY FOUR distinct people (no duplicate faces). "
            "Continuing seamlessly from frame 0 in a steady medium tracking shot (do NOT cut to a tight close-up), Sergeant-Major Morris crosses from "
            "the hearth past the chess table to the dark paneled mahogany parlour door on screen-right, opens the door onto the dark rainy night wind, "
            "turns up his weathered olive trench coat collar, pauses on the threshold for one solemn haunted glance back at Mr. White standing inside "
            "clutching the dried mummified monkey's paw in his right hand, and steps out closing the mahogany door behind him; Herbert remains beside "
            "the chessboard and Mrs. White stays seated in her floral armchair inside the warm parlour. "
            "Room positions: Morris crossing to and exiting through the open far-right mahogany doorway into rain; Mr. White standing center-left inside "
            "clutching the paw; Herbert at the chess table; Mrs. White seated in her floral armchair."
        ),
        "camera": (
            "Unbroken eye-level medium tracking shot following Sergeant-Major Morris smoothly across the parlour to the open mahogany doorway as he pauses "
            "to warn Mr. White (standing inside holding the paw) before stepping out into the stormy night and closing the door; keep a medium-wide framing "
            "showing both the open doorway and Mr. White inside; zero cuts."
        ),
        "action_beats": [
            "Sergeant-Major Morris turns from the hearth and strides across the parlour to the mahogany front door",
            "Morris opens the door onto the blue storm-lit night, turns up his olive coat collar, and pauses on the threshold",
            "Morris delivers his final warning back toward Mr. White clutching the dried paw, then steps out and closes the door",
        ],
    },
]


def main():
    base.ensure_bookstudio()
    pid = base.get_pid()
    pdir = base.DATA_DIR / pid
    print(f"[polish] target project: {pid} ({len(POLISH_SPECS)} shots)", flush=True)

    # 1. Script-edit + 100% GPU-resident Swift-Qwen4 re-direct (isolated from ComfyUI)
    base.start_qwen()
    for spec in POLISH_SPECS:
        sid = spec["shot_id"]
        ts = time.time()
        base.api(
            base.BOOKSTUDIO_URL,
            "POST",
            f"/api/projects/{pid}/shots/{sid}/script-edit",
            {
                "visual_prompt": spec["visual_prompt"],
                "camera": spec["camera"],
                "action_beats": spec["action_beats"],
            },
            timeout=60,
        )
        base.api(base.BOOKSTUDIO_URL, "POST", f"/api/projects/{pid}/shots/{sid}/direct", {}, timeout=240)
        print(f"[polish-direct] {sid} updated & re-directed in {time.time()-ts:.1f}s", flush=True)
    base.stop_qwen()

    # 2. ComfyUI PRISM_DMAD_PDMD_int8 1600x896 continuous_latent re-render (take-02)
    base.start_comfy()
    for spec in POLISH_SPECS:
        sid = spec["shot_id"]
        ts = time.time()
        print(f"[polish-render] starting {sid} (seed={spec['seed']})...", flush=True)
        upd = base.api(
            base.BOOKSTUDIO_URL,
            "POST",
            f"/api/projects/{pid}/shots/{sid}/regenerate",
            {"edit_instruction": "", "seed": spec["seed"]},
            timeout=1800,
        )
        sh = next(s for ch in upd["chapters"] for sc in ch["scenes"] for s in sc["shots"] if s["id"] == sid)
        print(
            f"[polish-render] {sid} COMPLETED in {time.time()-ts:.1f}s -> selected={sh.get('selected_attempt_id')} "
            f"cont={sh.get('continuation_mode')}",
            flush=True,
        )
    base.stop_comfy()

    # 3. 100% GPU-resident Swift-Qwen4 VLM re-review on all 3 polished shots
    base.start_qwen()
    results = []
    for spec in POLISH_SPECS:
        sid = spec["shot_id"]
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
        results.append(row)
        print(
            f"[polish-review] {sid} ({row['selected_attempt_id']}): pass={row['pass']} overall={row['overall']} "
            f"(char={row['char']} set={row['set']} act={row['act']}) in {row['sec']}s",
            flush=True,
        )
    rev_path = pdir / "polish_review_summary.json"
    rev_path.write_text(json.dumps(results, indent=2))
    Path("/content/act1_polish_review.json").write_text(json.dumps(results, indent=2))
    base.stop_qwen()

    # 4. Package ONLY the newly generated take-02 files + project.json + polish_review_summary.json (<45 MB)
    out = "/content/act1_v2_polish_takes.tar.gz"
    targets = [f"{pid}/project.json", f"{pid}/polish_review_summary.json"]
    p = json.loads((pdir / "project.json").read_text())
    for spec in POLISH_SPECS:
        sid = spec["shot_id"]
        sh = next(s for ch in p["chapters"] for sc in ch["scenes"] for s in sc["shots"] if s["id"] == sid)
        sel = sh.get("selected_attempt_id") or ""
        if sel:
            for rel in (
                f"{pid}/video/{sid}/{sel}.mp4",
                f"{pid}/video/{sid}/{sel}_last_frame.png",
                f"{pid}/video/{sid}/{sel}_tail.json",
            ):
                if (base.DATA_DIR / rel).exists():
                    targets.append(rel)
    subprocess.run(["tar", "-czf", out, "-C", str(base.DATA_DIR), *targets], check=True)
    print(f"[polish] DONE! Packaged {out} ({os.path.getsize(out)/(1024*1024):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
