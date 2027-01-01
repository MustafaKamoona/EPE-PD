"""Color checks for categorical chart palettes (color-vision deficiency, lightness, contrast).

The checks follow common data-visualization practice for categorical colors:

1. lightness band      OKLCH lightness inside [0.43, 0.78] on a white surface;
2. chroma floor        OKLCH chroma >= 0.10 (below it a hue reads as gray);
3. CVD separation      OKLab color difference (x100) between the compared slots under simulated
                       protanopia and deuteranopia (Machado, Oliveira and Fernandes, 2009, severity
                       1.0) >= 8 (6-8 is acceptable only with a secondary encoding);
4. normal-vision floor OKLab difference (x100) >= 15 under unsimulated vision;
5. contrast            WCAG contrast ratio against the surface >= 3:1 (otherwise the marks need
                       labels or a table).

``pairs="adjacent"`` compares neighboring slots (lines, bars); ``pairs="all"`` compares every pair
(scatter plots, where any two series may touch).
"""
from __future__ import annotations

import numpy as np

BAND = {"light": (0.43, 0.78), "dark": (0.48, 0.70)}
CHROMA_FLOOR = 0.10
CVD_TARGET, CVD_FLOOR = 8.0, 6.0
NORMAL_FLOOR = 15.0
CONTRAST_MIN = 3.0
MACHADO = {
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]]),
}


def _lin(h: str) -> np.ndarray:
    h = h.strip().lstrip("#")
    s = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def _oklab(rgb_lin: np.ndarray) -> np.ndarray:
    r, g, b = rgb_lin
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.array([0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
                     1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
                     0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_])


def oklch(h: str) -> tuple[float, float]:
    L, a, b = _oklab(_lin(h))
    return float(L), float(np.hypot(a, b))


def delta_e(h1: str, h2: str, kind: str | None = None) -> float:
    def lab(h):
        x = _lin(h)
        if kind:
            x = np.clip(MACHADO[kind] @ x, 0.0, 1.0)
        return _oklab(x)
    return float(100 * np.linalg.norm(lab(h1) - lab(h2)))


def contrast(h1: str, h2: str) -> float:
    def lum(h):
        r, g, b = _lin(h)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    hi, lo = sorted([lum(h1), lum(h2)], reverse=True)
    return float((hi + 0.05) / (lo + 0.05))


def validate(palette, mode: str = "light", surface: str = "#ffffff", pairs: str = "adjacent") -> dict:
    """Return a report of the checks and ``ok`` (False on any hard failure)."""
    lo, hi = BAND[mode]
    rep, ok = {}, True
    off = [(c, round(oklch(c)[0], 3)) for c in palette if not lo <= oklch(c)[0] <= hi]
    rep["lightness_band"] = ("PASS" if not off else "FAIL", off)
    ok &= not off
    lowc = [(c, round(oklch(c)[1], 3)) for c in palette if oklch(c)[1] < CHROMA_FLOOR]
    rep["chroma_floor"] = ("PASS" if not lowc else "FAIL", lowc)
    ok &= not lowc
    n = len(palette)
    pl = [(i, j) for i in range(n) for j in range(i + 1, n)] if pairs == "all" else [(i, i + 1) for i in range(n - 1)]
    cvd = min(((delta_e(palette[i], palette[j], k), k, palette[i], palette[j]) for k in ("protan", "deutan")
               for i, j in pl), default=(99.0, "", "", ""))
    state = "PASS" if cvd[0] >= CVD_TARGET else ("WARN" if cvd[0] >= CVD_FLOOR else "FAIL")
    rep["cvd_separation"] = (state, cvd)
    ok &= state != "FAIL"
    nv = min(((delta_e(palette[i], palette[j]), palette[i], palette[j]) for i, j in pl), default=(99.0, "", ""))
    rep["normal_vision_floor"] = ("PASS" if nv[0] >= NORMAL_FLOOR else "FAIL", nv)
    ok &= nv[0] >= NORMAL_FLOOR
    low = [(c, round(contrast(c, surface), 2)) for c in palette if contrast(c, surface) < CONTRAST_MIN]
    rep["contrast"] = ("PASS" if not low else "WARN", low)
    return dict(report=rep, ok=bool(ok))
