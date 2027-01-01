"""Reader for MATLAB ``table`` variables stored in MAT-file v7 (MCOS opaque objects).

The Oxford path-dependent degradation datasets store every test record as a MATLAB ``table``.
SciPy alone returns such variables as undecoded ``MatlabOpaque`` handles. The ``mat-io`` package
(``import matio``) decodes the MCOS subsystem, but its release 0.4.2 expects the opaque-object field
names introduced in SciPy 1.16 (``_TypeSystem``, ``_Class``, ``_ObjectMetadata``) and a table
attribute (``versionSavedFrom``) that tables written by older MATLAB releases do not carry. SciPy
1.16 requires Python >= 3.11, whereas this project is pinned to Python 3.10. This module therefore

1. renames the SciPy 1.15 opaque fields (``s1`` type system, ``s2`` class name, ``arr`` metadata)
   to the names expected by ``mat-io``, and
2. converts the decoded table properties (``varnames``, ``data``, ``nrows``) into a
   :class:`pandas.DataFrame` without relying on the version attribute.

Only reading is supported. The raw files are never modified.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab._mio5_params import MatlabOpaque

import matio.matio5 as _m5
import matio.mat_opaque_tools as _mot

_NEW_FIELDS = [("_TypeSystem", "O"), ("_Class", "O"), ("_ObjectMetadata", "O")]


def _as_str(x) -> str:
    if isinstance(x, np.ndarray):
        x = x.ravel()[0] if x.size else ""
    return x.decode() if isinstance(x, bytes) else str(x)


def _canonical_opaque(arr):
    names = arr.dtype.names or ()
    if "s0" not in names:
        return arr
    new = np.empty(arr.shape, dtype=_NEW_FIELDS)
    for idx in np.ndindex(arr.shape):
        new[idx] = (_as_str(arr[idx]["s1"]), _as_str(arr[idx]["s2"]), arr[idx]["arr"])
    return MatlabOpaque(new)


def _table_to_frame(props, **_kwargs) -> pd.DataFrame:
    varnames = [_as_str(v) for v in np.asarray(props["varnames"]).ravel()]
    data = props["data"]
    nrows = int(np.asarray(props["nrows"]).ravel()[0])
    cols = {}
    for i, name in enumerate(varnames):
        col = data[0, i]
        col = np.asarray(col)
        if col.ndim == 2 and col.shape[1] == 1:
            cols[name] = col[:, 0]
        elif col.ndim == 2:
            for j in range(col.shape[1]):
                cols[f"{name}_{j + 1}"] = col[:, j]
        else:
            cols[name] = col.ravel()
    df = pd.DataFrame(cols)
    if len(df) != nrows:
        raise ValueError(f"decoded table has {len(df)} rows, header says {nrows}")
    return df


_ORIGINAL_NEW_OPAQUE = _m5.new_opaque_object
_m5.new_opaque_object = lambda arr: _ORIGINAL_NEW_OPAQUE(_canonical_opaque(arr))
_mot.MAT_TO_PY["table"] = _table_to_frame


def load_mat(source) -> dict:
    """Load a MAT-file (path, bytes or file object) and decode MATLAB tables to DataFrames."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    m = loadmat(source)
    ss = m.pop("__function_workspace__", None)
    if ss is None:
        return {k: v for k, v in m.items() if not k.startswith("__")}
    byte_order = "<" if ss[0, 2] == b"I"[0] else ">"
    ss_array = _m5.read_subsystem(ss, byte_order, False, False)
    mcos = _canonical_opaque(ss_array[0, 0]["MCOS"])
    if mcos["_Class"].item() != "FileWrapper__":
        raise ValueError("unexpected MATLAB subsystem layout")
    with _m5.get_matio_context():
        wrapper = _m5.set_file_wrapper()
        wrapper.init_load(mcos[0]["_ObjectMetadata"], byte_order, False, False)
        out = {}
        for key, val in m.items():
            if not key.startswith("__"):
                out[key] = _m5.find_matlab_opaque(val)
    return out


def load_table(source) -> pd.DataFrame:
    """Load the single table stored in a MAT-file."""
    tables = [v for v in load_mat(source).values() if isinstance(v, pd.DataFrame)]
    if len(tables) != 1:
        raise ValueError(f"expected exactly one table, found {len(tables)}")
    return tables[0]


def load_table_from_zip(zip_path: Path, member: str) -> pd.DataFrame:
    """Load a table from a member of a zip archive without extracting it to disk."""
    with zipfile.ZipFile(zip_path) as z:
        return load_table(z.read(member))
