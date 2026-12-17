"""Record combine_sharegpt's milestone-2 golden run as replayable stage entries, and hold it to the pinned m2 dump.

The pinned golden m2 (fixtures/golden/m2) keeps only the final dump and the export: tests/e2e/golden_m2.py leaves out
the recorded model calls and keeps no vectors, so its near-duplicate tables cannot be replayed from the pin alone. This
runs the same run (golden_m2.run_m2's corpus, configuration, stub roles and every stage) one stage execution at a time
through the reference's own golden recorder (tests/golden/recorder.py: Recorder, portable_config, save_caches,
save_media), so each stage's change of state is an entry, model_call rows included, and the vector caches and files
are saved beside them. The final state is then dumped and compared with the pinned m2 files by golden_m2.differing
(decimal strings within 1e-5, everything else exactly); any difference fails the recording.

Run with the reference's own interpreter, from anywhere, the reference clone beside this script at 476a6f08:

    PYTHONDONTWRITEBYTECODE=1 /home/ai/Projects/combine_sharegpt/.venv/bin/python record_m2.py OUT_DIR
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "combine_sharegpt-476a6f08"
sys.path[:0] = [str(REFERENCE), str(REFERENCE / "tests"), str(REFERENCE / "tests" / "golden"), str(REFERENCE / "tests" / "e2e")]

import yaml  # noqa: E402

import combine_sharegpt.stages  # noqa: E402,F401  (registers every stage, as the tests' conftest does)
import golden_m2  # noqa: E402
from combine_sharegpt.golden import save_caches, save_media  # noqa: E402
from combine_sharegpt.stage import stage_order  # noqa: E402
from combine_sharegpt.stages import REGISTRY  # noqa: E402
from combine_sharegpt.store import Store  # noqa: E402
from golden import LEDGER, REFERENCE_FILE, build_corpus  # noqa: E402
from harness import models, pipeline  # noqa: E402
from recorder import Recorder, portable_config  # noqa: E402


def configure(directory: Path) -> Path:
    """golden_m2.run_m2's configuration, written without running it."""
    corpus = directory / "corpus"
    _, sources = build_corpus(corpus)
    stages = {"export-sft": {"output_dir": "work/out", "specs": ["openai_messages", "sharegpt"]}, **models.stage_configs(REGISTRY)}
    return pipeline.write_config(directory / "run", corpus, sources=sources, eval_references=[REFERENCE_FILE], stages=stages,
                                 models=models.models_config(models.roles(REGISTRY, REGISTRY)))


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as scratch:
        config = configure(Path(scratch))
        cfg = pipeline.load(config)
        out.mkdir(parents=True)
        with Store(cfg.database) as store:
            recorder = Recorder(store, cfg, out)
            reports = recorder.run([stage.name for stage in stage_order(REGISTRY)])
            save_caches(store, cfg, out)
        save_media(cfg, out)
        shutil.copytree(cfg.data_root, out / "corpus")
        portable_config(config, out)
        pipeline.dump_to(config, config.parent / "dump")
        wrong = golden_m2.differing(golden_m2.outputs(config))
        if wrong:
            sys.exit(f"the recorded run differs from the pinned golden m2 in {wrong}")
        dump = {name: data for name, data in pipeline.dump_bytes(config.parent / "dump").items() if name not in (*LEDGER, "model_call.jsonl")}
        exact = [name for name, data in sorted(dump.items()) if (golden_m2.GOLDEN / "dump" / name).read_bytes() == data]
        print(f"{recorder.count} entries under {out}; {len(exact)} of {len(dump)} dump files byte-identical to the pin")
        for name, data in sorted(dump.items()):
            if name not in exact:
                print(f"  within tolerance only: {name}")
        print("stage statuses:", {name: report.status for name, report in reports.items()})


if __name__ == "__main__":
    main()
