"""Run the EPE-PD pipeline end to end: stages s00-s23, the unit tests and the figure notebook.

Usage (from the project root, with the environment of ``requirements.txt``)::

    python Code/scripts/run_all.py                    # every stage, tests, notebook check
    python Code/scripts/run_all.py --from s14         # resume from a stage
    python Code/scripts/run_all.py --only s22 s23     # selected stages
    python Code/scripts/run_all.py --skip-notebook --skip-tests

Each stage reads the raw data (``All_Data/``) or the outputs of earlier stages and writes its own
outputs (``Data/``, ``Models/``, ``Results/``, ``Tables/``); its console output is saved to
``Logs/<stage>.log``. The pipeline stops at the first failing stage. Run times on a laptop with
8 cores (16 threads) and 16 GB of memory: s18 about 5 h (virtual population of 200 000 members,
convergence, sensitivity and the real-cell check; about 2 h of it for the real-cell check), s01 26 min (4 workers), s15 21 min, s19 7 min, s12 6 min, s05
4 min, s02 and s14 3 min each, s06, s08 and s16 2 min each, the others 1 min or less; all stages except
s18, with tests and notebook, 1 h 20 min.

The notebook ``EPE-PD_Figures_Production.ipynb`` is executed in memory (the file on disk is not changed);
it regenerates every figure from the saved results in ``Results/``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "Code" / "pipeline"
LOGS = ROOT / "Logs"
NOTEBOOK = ROOT / "EPE-PD_Figures_Production.ipynb"


def stage_id(script: Path) -> str:
    return script.stem.split("_")[0]


def stages() -> list[Path]:
    """Stage scripts in execution order.

    The stages run in the order of their numbers, except that s13 (knee detection and degradation
    regimes) runs before s08, which reads the regime labels written by s13. Stage s13 itself needs
    only the outputs of s01, s03 and s05.
    """
    ordered = sorted(PIPELINE.glob("s[0-9][0-9]*_*.py"))
    knee = [s for s in ordered if stage_id(s) == "s13"]
    rest = [s for s in ordered if stage_id(s) != "s13"]
    i = next(k for k, s in enumerate(rest) if stage_id(s) == "s08")
    return rest[:i] + knee + rest[i:]


def run_stage(script: Path) -> float:
    LOGS.mkdir(exist_ok=True)
    t0 = time.time()
    with open(LOGS / f"{script.stem}.log", "w", encoding="utf-8") as log:
        r = subprocess.run([sys.executable, "-W", "ignore", "-u", str(script)], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"{script.stem} failed (exit code {r.returncode}); see Logs/{script.stem}.log")
    return time.time() - t0


def run_tests() -> None:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "Tests"], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("unit tests failed")


def run_notebook() -> float:
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(NOTEBOOK, as_version=4)
    t0 = time.time()
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    return time.time() - t0


def build_manifest() -> None:
    r = subprocess.run([sys.executable, str(ROOT / "Code" / "scripts" / "build_results_manifest.py")], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("result manifest failed")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", help="first stage to run, e.g. s14")
    ap.add_argument("--only", nargs="*", help="stages to run, e.g. s22 s23")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-notebook", action="store_true")
    a = ap.parse_args(argv)

    todo = stages()
    if a.only:
        unknown = set(a.only) - {stage_id(s) for s in todo}
        if unknown:
            raise SystemExit(f"unknown stage(s): {' '.join(sorted(unknown))}")
        todo = [s for s in todo if stage_id(s) in a.only]
    elif a.start:
        ids = [stage_id(s) for s in todo]
        if a.start not in ids:
            raise SystemExit(f"unknown stage: {a.start}")
        todo = todo[ids.index(a.start):]
    for s in todo:
        print(f"{s.stem:<40s}", end="", flush=True)
        print(f"{run_stage(s):8.0f} s", flush=True)
    if not a.skip_tests:
        run_tests()
    if not a.skip_notebook:
        print(f"{'figure notebook':<40s}{run_notebook():8.0f} s")
    build_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
