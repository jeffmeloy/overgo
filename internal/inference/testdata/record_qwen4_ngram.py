"""Record the Qwen4-35B-A3B n-gram reference (internal/inference/testdata/qwen4_ngram.json).

The hashing is the original code of huggingface/transformers at e0eb2810 (modeling_qwen4_exp.py, sha256 87c27c88...):
the module-level constants, _splitmix64, _build_layer_multipliers, _is_prime, _find_nth_prime_after and the class
Qwen4ExpTextNGramEmbedding are taken from its AST unchanged. The only adapter is the embedding storage: the 160M-row
table is not allocated, an embedding that records the ids it is asked for stands in for nn.Embedding. The rows are
read from the real second Q8_0 shard and dequantized by gguf-py (gguf.quants), not by overgo.

Usage (CPU only, reads the model files, writes OUT):
  python -I record_qwen4_ngram.py MODELING CONFIGURATION CONFIG SHARD1 SHARD2 OUT
"""

import ast
import base64
import hashlib
import json
import math
import sys

import numpy as np
import torch
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import dequantize

MODELING, CONFIGURATION, CONFIG, SHARD1, SHARD2, OUT = sys.argv[1:7]

ORIGINAL_NAMES = {
    "_MASK64", "_SPLITMIX_GAMMA", "_SPLITMIX_M1", "_SPLITMIX_M2", "_PRIME_1",
    "_splitmix64", "_build_layer_multipliers", "_is_prime", "_find_nth_prime_after", "Qwen4ExpTextNGramEmbedding",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def original_nodes(path, names):
    tree = ast.parse(open(path).read())
    kept = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            kept.append(node)
        elif isinstance(node, ast.Assign) and any(getattr(t, "id", None) in names for t in node.targets):
            kept.append(node)
    found = {getattr(n, "name", None) or n.targets[0].id for n in kept}
    if found != names:
        raise SystemExit(f"original names missing: {sorted(names - found)}")
    return ast.Module(body=kept, type_ignores=[])


def default_seed(path):
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "seed":
            return ast.literal_eval(node.value)
    raise SystemExit("configuration declares no seed default")


class RecordingEmbedding(torch.nn.Module):
    """Stands in for nn.Embedding: keeps the table's extents and the ids looked up, allocates no table."""

    def __init__(self, rows, width):
        super().__init__()
        self.rows, self.width, self.ids = rows, width, []
        self.weight = torch.empty(0)

    def forward(self, ids):
        self.ids.append(ids.clone())
        return torch.zeros(ids.shape + (0,))


class AdapterNN:
    Module, Buffer, Embedding = torch.nn.Module, torch.nn.Buffer, RecordingEmbedding


namespace = {"torch": torch, "nn": AdapterNN, "math": math, "Cache": object, "Qwen4ExpTextConfig": object}
exec(compile(original_nodes(MODELING, ORIGINAL_NAMES), MODELING, "exec"), namespace)

text = json.load(open(CONFIG))["text_config"]
seed = text.get("seed", default_seed(CONFIGURATION))


class Config:
    ngram_size = text["ngram_size"]
    heads_per_ngram = text["heads_per_ngram"]
    vocab_size = text["vocab_size"]
    ngram_vocab_size_base = text["ngram_vocab_size_base"]
    make_ngram_vocab_size_divisible_by = text["make_ngram_vocab_size_divisible_by"]
    eos_token_id = text["eos_token_id"]


Config.seed = seed
# modeling_qwen4_exp: ple_layer_ids are one-indexed; the layer at index layer_idx is ple layer ple_layer_ids.index(layer_idx+1).
layer_idx = text["ple_layer_ids"][0] - 1
module = namespace["Qwen4ExpTextNGramEmbedding"](Config, text["ple_embed_dim"], layer_idx, text["ple_layer_ids"].index(layer_idx + 1))
heads = module.ngram_heads
context = module.context_len


def ids_of(sequence):
    """Upstream ids of each token of a sequence run from its start without a cache: (tokens, heads)."""
    module.ngram_embedding.ids.clear()
    module(torch.tensor([sequence], dtype=torch.long), None)
    return module.ngram_embedding.ids[0][0].tolist()


def history_of(sequence):
    """The context upstream's cache keeps after the sequence: its last context_len tokens, padded with EOS before it."""
    padded = [Config.eos_token_id] * context + list(sequence)
    return padded[-context:]


def find_collision(priors, order):
    """Two contexts of the given order (2: bigram, 3: trigram) whose last token differs and that hash to one row of
    one head of that order, found by running every last token after each prior through the original module."""
    first = (order - 2) * module.heads_per_ngram
    seen = {}
    vocab = torch.arange(Config.vocab_size, dtype=torch.long)
    for prior in priors:
        batch = torch.cat([torch.tensor([prior], dtype=torch.long).expand(Config.vocab_size, -1), vocab[:, None]], dim=1)
        module.ngram_embedding.ids.clear()
        module(batch, None)
        rows = module.ngram_embedding.ids[0][:, -1, first:first + module.heads_per_ngram]
        for head in range(module.heads_per_ngram):
            for token, row in enumerate(rows[:, head].tolist()):
                key = (head, row)
                if key in seen and seen[key][0] != tuple(prior):
                    return seen[key][1], list(prior) + [token], first + head, row
                seen.setdefault(key, (tuple(prior), list(prior) + [token]))
    raise SystemExit("no collision")


# Ordinary text-range ids, the vocabulary's ends and the control tokens of the pinned reference.
EOS, IM_START, IM_END = Config.eos_token_id, 248045, 248046
VISION_START, IMAGE_PAD, VISION_END = 248053, 248056, 248054
bigram_a, bigram_b, bigram_head, bigram_row = find_collision([[9707], [21806]], 2)
trigram_a, trigram_b, trigram_head, trigram_row = find_collision([[785, 3974], [1207, 3974]], 3)

whole = (
    [IM_START, 198] + bigram_a + trigram_a + [EOS, 0, EOS, EOS]
    + [VISION_START, IMAGE_PAD, IMAGE_PAD, VISION_END] + bigram_b + [Config.vocab_size - 1] + trigram_b + [EOS, 198]
)
whole_ids = ids_of(whole)

cases = [{"name": "whole", "start": 0, "past": [], "tokens": whole, "rows": whole_ids, "history": history_of(whole)}]
# Chunked prefill and reuse: each chunk starts from the history the one before it left, the first two shorter than the
# context, then a single token as decode steps take them.
start = 0
for size in [1, 2, 4, 1, 3, 5, 1, 1, len(whole)]:
    end = min(start + size, len(whole))
    if start == end:
        break
    cases.append({"name": "chunked", "start": start, "past": history_of(whole[:start]) if start else [],
                  "tokens": whole[start:end], "rows": whole_ids[start:end], "history": history_of(whole[:end])})
    start = end
# Rollback: a continuation after keeping only the first kept tokens, as a rejected draft or an edited turn leaves them.
for kept, alternative in [(6, [EOS, 42]), (17, [IMAGE_PAD, 5])]:
    sequence = whole[:kept] + alternative
    cases.append({"name": "rollback", "start": kept, "past": history_of(whole[:kept]), "tokens": alternative,
                  "rows": ids_of(sequence)[kept:], "history": history_of(sequence)})

shard1, shard2 = GGUFReader(SHARD1), GGUFReader(SHARD2)


def field(reader, key):
    item = reader.fields[key]
    values = [item.parts[index].tolist() for index in item.data]
    values = [value[0] if isinstance(value, list) and len(value) == 1 else value for value in values]
    return values


prefix = "qwen4exp."
metadata = {key: field(shard1, prefix + key) for key in [
    "ple.layers", "ple.ngram_size", "ple.heads_per_ngram", "ple.conv_kernel", "ple.eos_token_id", "ple.image_token_id",
    "embedding_length_per_layer_input", "ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes",
    "embedding_length", "block_count"]}
metadata = {key: value[0] if len(value) == 1 and key not in ("ple.layers",) else value for key, value in metadata.items()}
metadata["vocabulary"] = len(shard1.fields["tokenizer.ggml.tokens"].data)

(table,) = [t for t in shard2.tensors if t.name == "per_layer_token_embd.weight"]
if table.tensor_type != GGMLQuantizationType.Q8_0:
    raise SystemExit(f"table type {table.tensor_type}")
width, count = int(table.shape[0]), int(table.shape[1])
row_bytes = int(table.n_bytes) // count
header = open(SHARD2, "rb").read(int(table.data_offset))
memory = np.memmap(SHARD2, dtype=np.uint8, mode="r")

last_head_row = module.total_vocab_size - 1
# The shard's first data row, the first head's last row and the second's first, the last row a head addresses and the
# last padding row, which ends the shard.
edge_rows = [0, module.head_offsets[1] - 1, module.head_offsets[1], last_head_row, count - 1]

selected = sorted({row for case in cases for token_rows in case["rows"] for row in token_rows} | set(edge_rows))


def raw(row):
    at = int(table.data_offset) + row * row_bytes
    return bytes(memory[at:at + row_bytes])


def dequantized(rows):
    out = np.concatenate([dequantize(np.frombuffer(raw(row), dtype=np.uint8), GGMLQuantizationType.Q8_0).astype("<f4") for row in rows])
    return hashlib.sha256(out.tobytes()).hexdigest()


for case in cases:
    case["embedding_sha256"] = dequantized([row for token_rows in case["rows"] for row in token_rows])

fixture = {
    "provenance": {
        "repository": "huggingface/transformers", "revision": "e0eb2810ac1b2caf6d082f247d8d37162ecf67a0",
        "source_sha256": sha256_file(MODELING), "configuration_sha256": sha256_file(CONFIGURATION),
        "config": "Qwen/Qwen4-35B-A3B@c93e56b8 config.json", "config_sha256": sha256_file(CONFIG),
        "torch": torch.__version__, "dequantizer": "gguf-py gguf.quants Q8_0",
        "adapters": "Only the embedding storage is supplied (no table is allocated; the ids looked up are recorded); the hashing is the original AST.",
        "recorder": "overgo_lead/rows/record_qwen4_ngram.py",
    },
    "upstream": {
        "seed": seed, "layer_index": layer_idx, "multipliers": module.layer_multipliers.tolist(),
        "offsets": module.head_offsets, "vocab_sizes": module.head_vocab_sizes, "padded_rows": module.ngram_embedding.rows,
        "row_width": module.ngram_embedding.width,
    },
    "metadata": metadata,
    "table": {"shard": 1, "path": "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", "bytes": int(memory.shape[0]),
              "header": header.hex(), "data_offset": int(table.data_offset), "rows": count, "width": width, "row_bytes": row_bytes},
    "collisions": [
        {"contexts": [bigram_a, bigram_b], "head": bigram_head, "row": bigram_row},
        {"contexts": [trigram_a, trigram_b], "head": trigram_head, "row": trigram_row},
    ],
    "edges": {"rows": edge_rows, "embedding_sha256": dequantized(edge_rows)},
    "rows": selected,
    "row_data": base64.b64encode(b"".join(raw(row) for row in selected)).decode(),
    "cases": cases,
}
with open(OUT, "w") as handle:
    json.dump(fixture, handle, separators=(",", ":"))
    handle.write("\n")
print(f"{len(cases)} cases, {len(selected)} rows, {len(json.dumps(fixture, separators=(',', ':')))} bytes")
