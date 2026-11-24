"""Run the full experiment pipeline for one dataset.

Usage
-----
    python scripts/run_experiments.py --dataset adult
    python scripts/run_experiments.py --dataset bank --data-path data/bank-additional-full.csv
    python scripts/run_experiments.py --dataset compas --fast        # smoke test (a few minutes)

The script takes src/dam_experiments.py (the source of notebooks/dam_experiments.ipynb),
sets the dataset and run mode, executes it as a notebook, and writes the executed notebook
to results/<dataset>/executed_<dataset>.ipynb. Results are written incrementally to
results/<dataset>/; an interrupted run resumes where it stopped.
"""
import argparse
import os
import sys
import time

import jupytext
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["adult", "bank", "compas", "synthetic"])
    p.add_argument("--data-path", default=None, help="local CSV; default: download from the public source")
    p.add_argument("--fast", action="store_true", help="small smoke-test configuration")
    p.add_argument("--no-estimate", action="store_true", help="skip the runtime estimate cell")
    a = p.parse_args()

    src = open(os.path.join(ROOT, "src", "dam_experiments.py"), encoding="utf-8").read()
    src = src.replace('DATASET="adult",', f'DATASET="{a.dataset}",', 1)
    src = src.replace("FAST = True", f"FAST = {a.fast}", 1)
    src = src.replace('OUT_DIR="results",', f'OUT_DIR={os.path.join(ROOT, "results")!r},', 1)
    if a.data_path:
        src = src.replace("DATA_PATH=None,", f"DATA_PATH={os.path.abspath(a.data_path)!r},", 1)
    if a.no_estimate:
        src = src.replace("ESTIMATE_FIRST = True", "ESTIMATE_FIRST = False", 1)

    nb = jupytext.reads(src, fmt="py:percent")
    out_dir = os.path.join(ROOT, "results", a.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_nb = os.path.join(out_dir, f"executed_{a.dataset}.ipynb")
    t = time.time()
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": ROOT}}).execute()
    finally:
        jupytext.write(nb, out_nb)
    print(f"{a.dataset}: done in {time.time() - t:.0f}s -> {out_nb}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
