"""Stage 1 - Oxford datasets: inventory and per-record feature extraction (checkpointed).

Reads every cell-test record of the Oxford path-dependent degradation datasets (Parts 1-3) directly
from the original zip archives, identifies the reference performance tests from their electrical
signature and stores, per record, the RPT features, pulse resistances, pseudo-OCV curves and
profile-cycle capacities in ``Data/Cache/oxford``. Records that are already cached (same zip-member
CRC) are skipped, so the stage can be interrupted and resumed.

Outputs (``Data/Processed``): oxford_inventory.csv, oxford_files.parquet, oxford_rpt_raw.parquet,
oxford_pulses.parquet, oxford_curves.parquet, oxford_cycles.parquet.

Usage:  python Code/pipeline/s01_extract_oxford.py [--workers 3] [--overwrite]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from joblib import Parallel, delayed  # noqa: E402

from epepd.config import DATA_PROCESSED, LOGS, ensure_dirs  # noqa: E402
from epepd.data import oxford  # noqa: E402


def _work(row, overwrite):
    t0 = time.time()
    try:
        s = oxford.process_member(row, overwrite=overwrite)
        return dict(cell_id=row.cell_id, member=row.member, ok=True, seconds=time.time() - t0,
                    n_rpt=s.get("n_rpt"), error="")
    except Exception as exc:  # recorded and reported; the stage continues with other records
        return dict(cell_id=row.cell_id, member=row.member, ok=False, seconds=time.time() - t0, n_rpt=None,
                    error=f"{type(exc).__name__}: {exc}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    ensure_dirs()
    inv = oxford.inventory()
    inv.to_csv(DATA_PROCESSED / "oxford_inventory.csv", index=False)
    todo = inv[inv.use]
    print(f"{len(inv)} records, {int(inv.parse_error.sum())} unparsed names, {int(inv.duplicate.sum())} duplicate "
          f"members, {len(todo)} records used")
    # largest records first for better load balancing
    todo = todo.sort_values("size", ascending=False)
    results = Parallel(n_jobs=args.workers, verbose=5)(
        delayed(_work)(row, args.overwrite) for row in todo.itertuples(index=False))
    import pandas as pd

    log = pd.DataFrame(results)
    log.to_csv(LOGS / "s01_extract_oxford_records.csv", index=False)
    bad = log[~log.ok]
    print(f"processed {len(log)} records, {len(bad)} failures")
    if len(bad):
        print(bad.to_string())
    tables = oxford.load_cached(inv)
    for key, df in tables.items():
        path = DATA_PROCESSED / f"oxford_{'rpt_raw' if key == 'rpts' else key}.parquet"
        df.to_parquet(path, index=False)
        print(f"{path.name}: {len(df)} rows")


if __name__ == "__main__":
    main()
