"""Project paths, global constants and random-seed policy.

All paths are resolved relative to the project root so that the code runs unchanged on any machine.
Two locations can be redirected with environment variables (absolute or relative to the project root):

    EPEPD_RAW_DATA   folder holding the third-party raw datasets (default: All_Data/)
    EPEPD_RESULTS    folder holding the numerical results (default: Results/)
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _location(env: str, default: str) -> Path:
    value = os.environ.get(env)
    if not value:
        return PROJECT_ROOT / default
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


RAW_DATA = _location("EPEPD_RAW_DATA", "All_Data")
RAW_OXFORD = RAW_DATA / "Oxford_Path-Dependent_Degradation_Dataset"
RAW_BAYREUTH = RAW_DATA / "Bayreuth_2025_Dataset"
RAW_STANFORD = RAW_DATA / "Stanford_2026_Dataset"

DATA = PROJECT_ROOT / "Data"
DATA_PROCESSED = DATA / "Processed"
DATA_METADATA = DATA / "Metadata"
DATA_CACHE = DATA / "Cache"

MODELS = PROJECT_ROOT / "Models"
RESULTS = _location("EPEPD_RESULTS", "Results")
FIGURES = PROJECT_ROOT / "Figures"
TABLES = PROJECT_ROOT / "Tables"
LOGS = PROJECT_ROOT / "Logs"

# Master seed. Every stochastic computation derives its generator from this value and a fixed,
# documented stream label (see ``rng``) so that results do not depend on execution order.
MASTER_SEED = 20261205


def rng(label: str):
    """Return an independent NumPy generator for a named computation.

    The stream is derived deterministically from ``MASTER_SEED`` and the label, so adding or
    removing other stochastic computations never changes the random numbers of this one.
    """
    import hashlib

    import numpy as np

    digest = hashlib.sha256(f"{MASTER_SEED}:{label}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def ensure_dirs() -> None:
    """Create the output directory tree (idempotent)."""
    for d in (DATA_PROCESSED, DATA_METADATA, DATA_CACHE, MODELS, RESULTS, FIGURES, FIGURES / "Supplementary",
              TABLES, LOGS):
        d.mkdir(parents=True, exist_ok=True)
