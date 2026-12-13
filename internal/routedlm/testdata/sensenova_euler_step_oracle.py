"""SenseNova-U1's own Euler update on steps whose size is not BF16-exact: z, the guided velocity and the next z.

Produces: sensenova_euler_step_oracle.json, schema overgo.sensenova-euler-step-oracle/v1: for the frozen image-gen
    request 1 (docs/image_video_protocol.json's SenseNova-U1-8B-MoT-Infographic-V3/image-gen/1: 4 steps, shift 3, whose
    step sizes 0.1 and 0.15 are not BF16-exact), for every step the float32 timesteps and, at evenly spaced probes of
    the patchified latent, the z the step starts from, the guided velocity it steps by and the next z it reaches; and,
    over EVERY element of each step, how many next z values each candidate arithmetic for
        z = z + (t_next - t) * v_pred                    (modeling_neo_chat.py, t2i_generate)
    reproduces: bf16(z + bf16(bf16(dt)*v)), bf16(z + bf16(dt*v)) and bf16(z + dt*v), dt the float32 step size.
Original: the upstream SenseNova-U1 package shipped beside the weights, loaded exactly as
    scripts/python_golden_references/sensenova_frozen_native.py loads it (bfloat16, sdpa attention, vram_mode
    "balanced", cfg_norm "none", the whole guidance interval). z is read where the loop patchifies the picture for the
    step, the two velocities where _t2i_predict_v returns them, the next z where the loop hands it to unpatchify; the
    guided velocity is the loop's own expression over the captured tensors on the same device,
    v_pred_uncondition + cfg_scale * (v_pred_condition - v_pred_uncondition), and the script checks that the loop's
    own update over the captured z and that velocity gives the captured next z in every element before it records.
    Nothing in the package or the model's directory is written: run with -B.
Libraries: ComfyUI's venv on this machine (Python 3.13, torch 2.14.1+cu130), with transformers 4.57.1,
    tokenizers 0.22.1, huggingface-hub 0.36.2 and accelerate 1.10.1 placed before it on PYTHONPATH.

    PYTHONPATH=<transformers 4 overlay> python -B sensenova_euler_step_oracle.py --model-dir <SenseNova-U1-8B-MoT-Infographic-V3> \
        --frozen fixtures/sensenova/frozen_native.json --out sensenova_euler_step_oracle.json [--probes 64]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bf16(values: np.ndarray) -> np.ndarray:
    """Rounds float64 values to BF16 (8 significant bits) once, ties to even."""
    mantissa, exponent = np.frexp(values)
    return np.ldexp(np.rint(mantissa * 256.0) / 256.0, exponent)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probes", type=int, default=64)
    parser.add_argument("--vram-mode", default="balanced")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    repo = model_dir / "SenseNova-U1"
    sys.path[:0] = [str(repo / "src"), str(repo)]
    spec = importlib.util.spec_from_file_location("sensenova_frozen_inference", repo / "examples" / "t2i" / "inference.py")
    inference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inference)
    inference.sensenova_u1.set_attn_backend("sdpa")
    import transformers

    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    case = frozen["cases"][0]
    request = case["request"]
    runner = inference.SenseNovaU1T2I(str(model_dir), device="cuda", dtype=torch.bfloat16, vram_mode=args.vram_mode)
    model = runner.model

    seen: dict[str, list] = {"z": [], "velocity": [], "next": [], "timesteps": []}
    patchify, unpatchify, schedule, predict = model.patchify, model.unpatchify, model._apply_time_schedule, model._t2i_predict_v

    def seen_patchify(x, size, *rest, **keywords):
        out = patchify(x, size, *rest, **keywords)
        if not rest and not keywords:  # the step's z; the picture's own patches pass channel_first
            seen["z"].append(out.detach().clone())
        return out

    def seen_unpatchify(x, *rest, **keywords):
        seen["next"].append(x.detach().clone())
        return unpatchify(x, *rest, **keywords)

    def seen_schedule(*positional, **keywords):
        timesteps = schedule(*positional, **keywords)
        seen["timesteps"].append(timesteps.detach().clone())
        return timesteps

    def seen_predict(*positional, **keywords):
        out = predict(*positional, **keywords)
        seen["velocity"].append(out.detach().clone())
        return out

    model.patchify, model.unpatchify, model._apply_time_schedule, model._t2i_predict_v = seen_patchify, seen_unpatchify, seen_schedule, seen_predict

    with torch.inference_mode(), runner._offload_ctx() as offloaded:
        offloaded.t2i_generate(runner.tokenizer, request["prompt"], image_size=(request["width"], request["height"]),
                               cfg_scale=request["cfg_scale"], cfg_norm="none", timestep_shift=request["timestep_shift"],
                               cfg_interval=(0.0, 1.0), num_steps=request["steps"], batch_size=1, seed=request["seed"])
        torch.cuda.synchronize()
        steps = request["steps"]
        if len(seen["timesteps"]) != 1 or len(seen["z"]) != steps or len(seen["next"]) != steps or len(seen["velocity"]) != 2 * steps:
            raise SystemExit(f"saw {len(seen['timesteps'])} schedules, {len(seen['z'])} z, {len(seen['velocity'])} velocities and {len(seen['next'])} next z for {steps} steps")
        timesteps = seen["timesteps"][0]
        if timesteps.dtype != torch.float32:
            raise SystemExit(f"the schedule is {timesteps.dtype}")
        out_steps = []
        for index in range(steps):
            z, nxt = seen["z"][index], seen["next"][index]
            condition, uncondition = seen["velocity"][2 * index], seen["velocity"][2 * index + 1]
            t, t_next = timesteps[index], timesteps[index + 1]
            velocity = uncondition + request["cfg_scale"] * (condition - uncondition)
            again = z + (t_next - t) * velocity
            if z.dtype != torch.bfloat16 or velocity.dtype != torch.bfloat16 or nxt.dtype != torch.bfloat16 or not torch.equal(again, nxt):
                raise SystemExit(f"step {index}: dtypes {z.dtype} {velocity.dtype} {nxt.dtype}; the loop's update over the captured tensors differs from the captured next z in {int((again != nxt).sum())} elements")
            z64 = z.float().reshape(-1).cpu().numpy().astype(np.float64)
            v64 = velocity.float().reshape(-1).cpu().numpy().astype(np.float64)
            n64 = nxt.float().reshape(-1).cpu().numpy().astype(np.float64)
            dt = float((t_next - t).item())  # the float32 step size, exactly
            dt_bf16 = float(bf16(np.array([dt]))[0])
            reproduced = {
                "bf16(z+bf16(bf16(dt)*v))": int((bf16(z64 + bf16(dt_bf16 * v64)) == n64).sum()),
                "bf16(z+bf16(dt*v))": int((bf16(z64 + bf16(dt * v64)) == n64).sum()),
                "bf16(z+dt*v)": int((bf16(z64 + dt * v64) == n64).sum()),
            }
            elements = z64.size
            indices = [int(i * (elements - 1) / (args.probes - 1) + 0.5) for i in range(args.probes)]
            out_steps.append({"step": index, "timestep": float(t.item()), "next_timestep": float(t_next.item()),
                              "step_size": dt, "step_size_bf16": dt_bf16, "elements": elements, "reproduced": reproduced,
                              "indices": indices, "z": [float(z64[i]) for i in indices], "velocity": [float(v64[i]) for i in indices],
                              "next_z": [float(n64[i]) for i in indices]})
            print(f"step {index}: dt={dt!r} bf16(dt)={dt_bf16!r} elements={elements} reproduced={reproduced}", flush=True)

    record = {
        "schema": "overgo.sensenova-euler-step-oracle/v1",
        "source": {
            "inference_path": "examples/t2i/inference.py",
            "inference_sha256": sha256(repo / "examples" / "t2i" / "inference.py"),
            "modeling_path": "src/sensenova_u1/models/neo_unify/modeling_neo_chat.py",
            "modeling_sha256": sha256(repo / "src" / "sensenova_u1" / "models" / "neo_unify" / "modeling_neo_chat.py"),
            "config_sha256": sha256(model_dir / "config.json"),
            "tensor_index_sha256": sha256(model_dir / "model.safetensors.index.json"),
            "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "dtype": "bfloat16",
            "attention_backend": "sdpa", "vram_mode": args.vram_mode, "captured": datetime.date.today().isoformat(),
            "script": "sensenova_euler_step_oracle.py", "script_sha256": sha256(Path(__file__)),
        },
        "case": case["case"], "request": request, "steps": out_steps,
    }
    args.out.write_text(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
