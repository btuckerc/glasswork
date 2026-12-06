"""Display P3 <-> Oklab, CIE Lab, and CIEDE2000 colour math.

Oklab derivation for linear Display P3
--------------------------------------
Björn Ottosson's published linear sRGB -> LMS matrix (`SRGB_TO_LMS`) is
normalised so each row sums to 1.0000000000 (ensuring exact neutral preservation
for D65 grey `(v, v, v)` -> `LMS = (v, v, v)` -> `a = b = 0`).

Both sRGB (IEC 61966-2-1: R=(0.64, 0.33), G=(0.30, 0.60), B=(0.15, 0.06)) and
Display P3 (SMPTE RP 431-2: R=(0.68, 0.32), G=(0.265, 0.69), B=(0.15, 0.06))
share the CIE D65 white point (x=0.3127, y=0.3290). Therefore the exact linear
change of basis `P3_TO_SRGB = inv(SRGB_TO_XYZ) @ P3_TO_XYZ` maps `(1, 1, 1)` to
`(1, 1, 1)`, and composing:

    P3_TO_LMS = SRGB_TO_LMS @ P3_TO_SRGB
    LMS_TO_P3 = inv(P3_TO_LMS)

agrees identically with Ottosson's sRGB Oklab for any colour expressed in
either RGB space while preserving exact unit row sums (`[1, 1, 1]`) for
achromatic Display P3 greys.
"""

from __future__ import annotations

import numpy as np


def _rgb_to_xyz_matrix(
    rx: float,
    ry: float,
    gx: float,
    gy: float,
    bx: float,
    by: float,
    wx: float,
    wy: float,
) -> np.ndarray:
    """Exact 3x3 linear RGB -> CIE XYZ matrix from chromaticity coordinates."""
    m_prim = np.array(
        [
            [rx / ry, gx / gy, bx / by],
            [1.0, 1.0, 1.0],
            [(1.0 - rx - ry) / ry, (1.0 - gx - gy) / gy, (1.0 - bx - by) / by],
        ],
        dtype=np.float64,
    )
    xyz_w = np.array([wx / wy, 1.0, (1.0 - wx - wy) / wy], dtype=np.float64)
    scale = np.linalg.solve(m_prim, xyz_w)
    return m_prim * scale[None, :]


D65_XYZ: np.ndarray = np.array(
    [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290],
    dtype=np.float64,
)

SRGB_TO_XYZ: np.ndarray = _rgb_to_xyz_matrix(0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290)
P3_TO_XYZ: np.ndarray = _rgb_to_xyz_matrix(0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.3290)
P3_TO_SRGB: np.ndarray = np.linalg.solve(SRGB_TO_XYZ, P3_TO_XYZ)
P3_LUMA: np.ndarray = P3_TO_XYZ[1].copy()

# Björn Ottosson's published Oklab matrices for linear sRGB (bottosson.github.io/posts/oklab/)
SRGB_TO_LMS: np.ndarray = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)

P3_TO_LMS: np.ndarray = SRGB_TO_LMS @ P3_TO_SRGB
LMS_TO_P3: np.ndarray = np.linalg.inv(P3_TO_LMS)

LMS_TO_OKLAB: np.ndarray = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)

OKLAB_TO_LMS: np.ndarray = np.array(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ],
    dtype=np.float64,
)


def p3_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert linear Display P3 RGB (..., 3) to Oklab (..., 3)."""
    arr = np.asarray(rgb, dtype=np.float64)
    lms = arr @ P3_TO_LMS.T
    lms_c = np.cbrt(lms)
    return lms_c @ LMS_TO_OKLAB.T


def oklab_to_p3(lab: np.ndarray) -> np.ndarray:
    """Convert Oklab (..., 3) to linear Display P3 RGB (..., 3)."""
    arr = np.asarray(lab, dtype=np.float64)
    lms_c = arr @ OKLAB_TO_LMS.T
    lms = lms_c * lms_c * lms_c
    return lms @ LMS_TO_P3.T


def p3_to_cielab(rgb: np.ndarray) -> np.ndarray:
    """Convert non-negative linear Display P3 RGB (..., 3) to CIE L*a*b* (D65)."""
    arr = np.maximum(np.asarray(rgb, dtype=np.float64), 0.0)
    xyz = arr @ P3_TO_XYZ.T
    rel = xyz / D65_XYZ
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(rel > eps, np.cbrt(rel), (kappa * rel + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Exact CIEDE2000 colour difference per Sharma, Wu & Dalal (2005)."""
    l1 = np.asarray(lab1, dtype=np.float64)
    l2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = l1[..., 0], l1[..., 1], l1[..., 2]
    L2, a2, b2 = l2[..., 0], l2[..., 1], l2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = 0.5 * (C1 + C2)
    Cbar7 = Cbar**7
    G = 0.5 * (1.0 - np.sqrt(Cbar7 / (Cbar7 + 25.0**7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where((C1p * C2p) == 0.0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(0.5 * dhp))

    Lbarp = 0.5 * (L1 + L2)
    Cbarp = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hdiff = np.abs(h1p - h2p)
    hbarp = np.where(
        (C1p * C2p) == 0.0,
        hsum,
        np.where(
            hdiff <= 180.0,
            0.5 * hsum,
            np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hbarp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbarp))
        + 0.32 * np.cos(np.radians(3.0 * hbarp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbarp - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hbarp - 275.0) / 25.0) ** 2))
    Cbarp7 = Cbarp**7
    RC = 2.0 * np.sqrt(Cbarp7 / (Cbarp7 + 25.0**7))
    Lbarp50_2 = (Lbarp - 50.0) ** 2
    SL = 1.0 + (0.015 * Lbarp50_2) / np.sqrt(20.0 + Lbarp50_2)
    SC = 1.0 + 0.045 * Cbarp
    SH = 1.0 + 0.015 * Cbarp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    term_L = dLp / SL
    term_C = dCp / SC
    term_H = dHp / SH
    return np.sqrt(np.maximum(0.0, term_L * term_L + term_C * term_C + term_H * term_H + RT * term_C * term_H))


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Display-linear [0, 1] RGB -> sRGB transfer curve [0, 1] (for Display P3 PNG display)."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
