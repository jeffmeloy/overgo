"""Record the split-family chain of combine_sharegpt's tests/near/test_split_families.py as golden runs.

The pinned reference (combine_sharegpt at 476a6f08fce7fc7ff4070a0f8f5f0ebf95bc6149, a clone beside this script) runs
the test's own corpus and configuration (build, configure) through the stages the test runs (NAMES), one stage
execution at a time, with the reference's own golden recorder (tests/golden/recorder.py: Recorder, portable_config,
save_caches, save_media): the entries, the corpus, the portable config.yaml, the vector caches and files. Two runs:

  withheld  configure(..., max_family=2): test_an_oversized_family_withholds_the_bridge, C withheld
  merged    configure(...):               test_a_chain_of_accepted_pairs_lands_in_one_partition, one family of three

Run with the reference's own interpreter, from anywhere:

    PYTHONDONTWRITEBYTECODE=1 /home/ai/Projects/combine_sharegpt/.venv/bin/python record_split_families.py OUT_DIR
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "combine_sharegpt-476a6f08"
sys.path[:0] = [str(REFERENCE), str(REFERENCE / "tests"), str(REFERENCE / "tests" / "golden"), str(REFERENCE / "tests" / "near")]

import combine_sharegpt.stages  # noqa: E402,F401  (registers every stage, as the tests' conftest does)
import test_split_families as scenario  # noqa: E402
from combine_sharegpt.golden import save_caches, save_media  # noqa: E402
from combine_sharegpt.store import Store  # noqa: E402
from harness import pipeline  # noqa: E402
from recorder import Recorder, portable_config  # noqa: E402

RUNS = {"withheld": {"max_family": 2}, "merged": {}}


def record(out: Path, related: dict) -> int:
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        config = scenario.configure(directory / "run", directory / "corpus", scenario.build(directory / "corpus"), **related)
        cfg = pipeline.load(config)
        out.mkdir(parents=True)
        with Store(cfg.database) as store:
            recorder = Recorder(store, cfg, out)
            recorder.run(scenario.NAMES)
            save_caches(store, cfg, out)
        save_media(cfg, out)
        shutil.copytree(cfg.data_root, out / "corpus")
        portable_config(config, out)
        return recorder.count


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    for name, related in RUNS.items():
        count = record(out / name, related)
        print(f"{name}: {count} entries under {out / name}")


if __name__ == "__main__":
    main()
