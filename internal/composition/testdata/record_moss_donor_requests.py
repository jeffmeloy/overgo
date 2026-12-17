"""Record the native MOSS-Image-SFT and donor Qwen3.5-4B requests for MOSS's text conditioning, with the pinned
ComfyUI-PlatoKeys alignment of each, for internal/composition's TestDonorAndNativeCapturesBindTheSameMOSSRequests.

The requests are the six prompts of fixtures/moss/tokenizer.safetensors (MOSS's real-checkpoint tokenizer fixture) and
one probe, a prompt holding the literal "<|audio_start|>", which MOSS's tokenizer reads as one special token and the
donor's as text. Each side renders its request as MOSS-Image-SFT's pipeline does (pipeline_moss_image.py
encode_prompt at 797fa8e6: one user message, add_generation_prompt, enable_thinking, the whole sequence truncated to
4096 tokens, each prompt encoded alone and unpadded) with its own pinned tokenizer and chat template, whose file
digests are checked against the repository's existing fixtures before anything is read: MOSS's against
fixtures/moss/tokenizer.safetensors, the donor's against fixtures/chat_modes/Qwen3.5-4B.json. The native ids are held
to the MOSS fixture's ids, and the donor's environment to that chat-modes fixture's thinking-on ids, so a tokenizers
version other than the fixtures' cannot change what is recorded unseen.

From the pinned reference (ComfyUI-PlatoKeys at 0749065b, the clone beside this script) it records, without porting
anything: each request's cumulative UTF-8 byte ends (calibrate_comfy.token_byte_ends), its donor-to-native alignment
both ways the reference aligns (calibrate_comfy.align_token_sequences, same-tokenizer and by shared UTF-8 byte ends,
its fixed five-token suffix), the text the reference's moss_image preset would encode (calibrate.format_prompts, which
strips the prompt), the common template prefix and suffix it down-weights over the six prompts
(calibrate.detect_common_prefix_suffix), its layer choice for MOSS's tap (calibrate_comfy.proportional_source_layers
with the moss_image preset's "last"), and its streaming statistics (math.SufficientStats) over the existing paired
activations of fixtures/moss/model-small-v3-cuda.safetensors, the 22-token request's last layer against its final
norm, summarized.

Run with the ComfyUI interpreter (transformers and torch), on the host, reading the data root read-only:

    PYTHONDONTWRITEBYTECODE=1 /home/ai/ComfyUI/.venv/bin/python -I record_moss_donor_requests.py REPO OUT.json
"""

from __future__ import annotations

import hashlib
import json
import platform
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "ComfyUI-PlatoKeys-0749065"
REFERENCE_COMMIT = "0749065bca41213d0a3c54b3ce8b887e346cf029"
sys.path.insert(0, str(REFERENCE))

import numpy  # noqa: E402
import tokenizers  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from plato_keys.math import SufficientStats  # noqa: E402
from scripts.calibrate import PRESETS, detect_common_prefix_suffix, format_prompts  # noqa: E402
from scripts.calibrate_comfy import align_token_sequences, proportional_source_layers, token_byte_ends  # noqa: E402

MODELS = Path("/home/ai/Projects/overgo_data/models")
NATIVE_DIR = MODELS / "MOSS-Image-SFT-797fa8e678b4f"
DONOR_DIR = MODELS / "Qwen3.5-4B"
PROCESSOR_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
MAX_TOKENS = 4096  # pipeline_moss_image.py encode_prompt(max_sequence_length=4096)
SUFFIX_TOKENS = 5  # calibrate_comfy.align_token_sequences' default, as the reference calls it
PROBE = "A sign that reads <|audio_start|> above a red door."


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safetensors(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    return json.loads(data[8 : 8 + size]), data[8 + size :]


def tensor(header: dict, payload: bytes, name: str) -> numpy.ndarray:
    entry = header[name]
    start, end = entry["data_offsets"]
    raw = payload[start:end]
    if entry["dtype"] == "I64":
        return numpy.frombuffer(raw, dtype=numpy.int64).reshape(entry["shape"])
    if entry["dtype"] == "BF16":
        bits = numpy.frombuffer(raw, dtype=numpy.uint16).astype(numpy.uint32) << 16
        return bits.view(numpy.float32).astype(numpy.float64).reshape(entry["shape"])
    raise ValueError(f"{name}: unsupported dtype {entry['dtype']}")


def processor(directory: Path, pinned: dict[str, str]) -> tuple[object, dict[str, str]]:
    files = {name: sha256(directory / name) for name in PROCESSOR_FILES}
    if files != pinned:
        raise SystemExit(f"{directory}: processor files {files} are not the pinned {pinned}")
    return AutoTokenizer.from_pretrained(str(directory)), files


def encoder(directory: Path) -> dict:
    path = directory / "config.json"
    config = json.loads(path.read_text())
    text = config.get("text_config", config)
    return {
        "config_sha256": sha256(path),
        "layers": text["num_hidden_layers"],
        "width": text["hidden_size"],
        "dtype": text["dtype"],
        "tap": "last_hidden_state",
    }


def request(tokenizer, prompt: str) -> dict:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    ids = tokenizer(text, truncation=True, max_length=MAX_TOKENS)["input_ids"]
    return {"text": text, "ids": ids, "byte_ends": token_byte_ends(tokenizer, ids)}


def alignment(source: list[int], target: list[int], source_tok, target_tok, same: bool) -> dict:
    src, tgt, content = align_token_sequences(
        source, target, source_tok, target_tok, suffix_tokens=SUFFIX_TOKENS, same_tokenizer=same
    )
    return {"donor": src, "native": tgt, "content": content}


def main(repo: Path, out: Path) -> None:
    if subprocess.run(["git", "-C", str(REFERENCE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip() != REFERENCE_COMMIT:
        raise SystemExit(f"{REFERENCE} is not at {REFERENCE_COMMIT}")
    moss_path = repo / "fixtures/moss/tokenizer.safetensors"
    moss_header, moss_payload = safetensors(moss_path)
    moss_meta = moss_header["__metadata__"]
    chat_modes_path = repo / "fixtures/chat_modes/Qwen3.5-4B.json"
    chat_modes = json.loads(chat_modes_path.read_text())

    native_tok, native_files = processor(NATIVE_DIR / "tokenizer", json.loads(moss_meta["tokenizer_files"]))
    donor_tok, donor_files = processor(DONOR_DIR, chat_modes["files"])

    thinking_on = next(case for case in chat_modes["cases"] if case["name"] == "thinking-on")
    rendered = donor_tok.apply_chat_template(thinking_on["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if rendered != thinking_on["text"] or donor_tok(rendered, add_special_tokens=False)["input_ids"] != thinking_on["ids"]:
        raise SystemExit("this environment does not reproduce fixtures/chat_modes/Qwen3.5-4B.json's thinking-on ids")

    prompts = json.loads(moss_meta["prompts"])
    templates = json.loads(moss_meta["rendered_templates"])
    preset = PRESETS["moss_image"]
    requests = []
    for name in sorted(prompts) + ["audio-token-probe"]:
        prompt = prompts.get(name, PROBE)
        native, donor = request(native_tok, prompt), request(donor_tok, prompt)
        if name in prompts:
            fixture_ids = tensor(moss_header, moss_payload, name + ".input_ids").reshape(-1).tolist()
            if native["ids"] != fixture_ids or native["text"] != templates[name]:
                raise SystemExit(f"{name}: the native request is not fixtures/moss/tokenizer.safetensors's")
        requests.append({
            "name": name,
            "prompt": prompt,
            "native": native,
            "donor": donor,
            "reference": {
                "preset_text": format_prompts([prompt], preset)[0],
                "same_tokenizer": alignment(donor["ids"], native["ids"], donor_tok, native_tok, True),
                "byte_spans": alignment(donor["ids"], native["ids"], donor_tok, native_tok, False),
            },
        })
    prefix, suffix = detect_common_prefix_suffix([r["native"]["ids"] for r in requests if r["name"] in prompts])

    small_path = repo / "fixtures/moss/model-small-v3-cuda.safetensors"
    small_header, small_payload = safetensors(small_path)
    source = tensor(small_header, small_payload, "t22.layer.3")[0]
    target = tensor(small_header, small_payload, "t22.final_norm")[0]
    stats = SufficientStats(source.shape[1], target.shape[1])
    stats.update(torch.from_numpy(source), torch.from_numpy(target), num_prompts=1)

    native_encoder, donor_encoder = encoder(NATIVE_DIR / "text_encoder"), encoder(DONOR_DIR)
    recorder = Path(__file__).resolve()
    document = {
        "reference": {
            "repository": "https://github.com/Nynxz/ComfyUI-PlatoKeys",
            "commit": REFERENCE_COMMIT,
            "files": {name: sha256(REFERENCE / name) for name in ("scripts/calibrate.py", "scripts/calibrate_comfy.py", "plato_keys/math.py")},
            "preset": {"name": preset.name, "source_layer": preset.source_layer, "target_layer": preset.target_layer,
                       "layer_norm": preset.target_layer_norm, "strip_prompt": preset.strip_prompt, "suffix_tokens": SUFFIX_TOKENS},
            "layers": {"donor_for_native_last": proportional_source_layers([native_encoder["layers"]], native_encoder["layers"], donor_encoder["layers"])},
            "template_prefix_tokens": prefix,
            "template_suffix_tokens": suffix,
            "statistics": {
                "fixture": "fixtures/moss/model-small-v3-cuda.safetensors",
                "fixture_sha256": sha256(small_path),
                "source": "t22.layer.3",
                "target": "t22.final_norm",
                "token_count": stats.token_count,
                "weight_sum": stats.weight_sum,
                "sum_x_norm_sq": stats.sum_x_norm_sq,
                "sum_y_norm_sq": stats.sum_y_norm_sq,
                "sum_xx_trace": float(stats.sum_xx.trace()),
                "sum_xx_frobenius": float(stats.sum_xx.norm()),
                "sum_xy_total": float(stats.sum_xy.sum()),
                "sum_xy_frobenius": float(stats.sum_xy.norm()),
                "sum_x_norm": float(stats.sum_x.norm()),
                "sum_y_norm": float(stats.sum_y.norm()),
            },
        },
        "recorder": {
            "path": "overgo_lead/recorders/" + recorder.name,
            "sha256": sha256(recorder),
            "python": platform.python_version(),
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "torch": torch.__version__,
        },
        "policy": {"role": "user", "add_generation_prompt": True, "enable_thinking": True, "max_tokens": MAX_TOKENS,
                   "padding": "none: each prompt encoded alone", "source": "MOSS-Image-SFT 797fa8e678b4f0a766271bf5103e6cd7a2faa999 pipeline_moss_image.py encode_prompt"},
        "native": {"model": "MOSS-Image-SFT", "commit": moss_meta["source_commit"], "processor": native_files,
                   "fixture": "fixtures/moss/tokenizer.safetensors", "fixture_sha256": sha256(moss_path), "encoder": native_encoder},
        "donor": {"model": "Qwen3.5-4B", "processor": donor_files, "fixture": "fixtures/chat_modes/Qwen3.5-4B.json",
                  "fixture_sha256": sha256(chat_modes_path), "encoder": donor_encoder},
        "requests": requests,
    }
    out.write_text(json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
