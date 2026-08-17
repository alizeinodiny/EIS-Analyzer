"""
Data preprocessing: robust outlier detection for impedance spectra.

Outliers are identified as points whose impedance deviates strongly from a
locally smooth "data path".  The path is estimated with a Savitzky-Golay
(local polynomial) fit of the real and imaginary parts on a uniform
log-frequency grid — this follows the *shape* of the spectrum (including its
curvature) rather than just echoing neighbouring points, so genuine outliers
stand out while normal spectral features do not.  Residuals are normalised by
the local modulus (EIS noise scales roughly with |Z|) and a point is flagged
when its residual exceeds ``sigma`` robust standard deviations (MAD-based).

Two actions are provided:

``remove``   delete the flagged points from the spectrum;
``correct``  replace the flagged points by the smoothed (interpolated) value,
             i.e. pull them back onto the data path ("check left and right and
             return the point to the data path").

Both operate on sorted (frequency, Z) arrays and return the cleaned data
together with the number of affected points.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

__all__ = ["find_outliers", "remove_outliers", "correct_outliers",
           "clean_spectrum"]


def _sorted(freq, Z):
    freq = np.asarray(freq, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    order = np.argsort(freq)
    return freq[order], Z[order]


def _smooth_path(lnf, Zre, Zim, window_length):
    """Savitzky-Golay smoothing of (Zre, Zim) as functions of ln(f), evaluated
    at the original ln(f) positions.  Returns (re_s, im_s)."""
    n = len(lnf)
    wl = int(window_length)
    if wl % 2 == 0:
        wl += 1
    if wl > n:
        wl = n if n % 2 == 1 else n - 1
    if wl < 5:
        # too few points: fall back to plain linear interpolation is not
        # meaningful; just return the data (caller handles detection).
        return Zre.copy(), Zim.copy()

    poly = 2 if wl > 5 else 2
    poly = min(poly, wl - 1)

    # interpolate onto a uniform ln(f) grid, smooth, and interpolate back
    grid = np.linspace(lnf.min(), lnf.max(), n)
    re_i = np.interp(grid, lnf, Zre)
    im_i = np.interp(grid, lnf, Zim)
    re_sg = savgol_filter(re_i, wl, poly)
    im_sg = savgol_filter(im_i, wl, poly)
    re_s = np.interp(lnf, grid, re_sg)
    im_s = np.interp(lnf, grid, im_sg)
    return re_s, im_s


def _default_window(n):
    wl = int(round(n / 5.0))
    if wl % 2 == 0:
        wl += 1
    return min(wl, n if n % 2 == 1 else n - 1)


def _detect(lnf, z, window, sigma, iters=3):
    """
    Robust detection: iteratively smooth with the currently-flagged points
    in-painted (replaced by interpolation), so outliers cannot distort the
    estimated data path.  Returns ``(mask, re_s, im_s)`` where ``re_s, im_s``
    is the final (robust) smoothed path.
    """
    n = len(z)
    mask = np.zeros(n, dtype=bool)
    re_s = im_s = None
    for _ in range(iters):
        re_w = z.real.copy()
        im_w = z.imag.copy()
        if mask.any():
            good = ~mask
            re_w[mask] = np.interp(lnf[mask], lnf[good], re_w[good])
            im_w[mask] = np.interp(lnf[mask], lnf[good], im_w[good])
        re_s, im_s = _smooth_path(lnf, re_w, im_w, window)
        resid = np.hypot(z.real - re_s, z.imag - im_s)
        rel_resid = resid / np.maximum(np.abs(z), 1e-12)

        med = np.median(rel_resid)
        mad = np.median(np.abs(rel_resid - med))
        robust_sigma = 1.4826 * mad
        if robust_sigma <= 0:
            robust_sigma = rel_resid.std()
        if robust_sigma <= 0:
            break
        new_mask = rel_resid > med + sigma * robust_sigma
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return mask, re_s, im_s


def find_outliers(freq, Z, window=None, sigma=4.0):
    """
    Return a boolean mask flagging outlier points (True = outlier).

    Parameters
    ----------
    freq, Z : array_like
        Spectrum (any order; internally sorted by frequency).
    window : int, optional
        Savitzky-Golay window length (points).  Default adapts to the data.
    sigma : float
        Robust threshold in units of the MAD (median absolute deviation).
    """
    f, z = _sorted(freq, Z)
    n = len(f)
    if n < 9:
        return np.zeros(n, dtype=bool)
    if window is None:
        window = _default_window(n)
    lnf = np.log(f)
    mask, _re_s, _im_s = _detect(lnf, z, window, sigma)
    return mask


def remove_outliers(freq, Z, window=None, sigma=4.0):
    """Delete outlier points.  Returns ``(freq, Z, n_removed)``."""
    mask = find_outliers(freq, Z, window, sigma)
    f, z = _sorted(freq, Z)
    keep = ~mask
    return f[keep], z[keep], int(mask.sum())


def correct_outliers(freq, Z, window=None, sigma=4.0):
    """Replace outlier points with the smoothed (interpolated) value.
    Returns ``(freq, Z, n_corrected)``."""
    f, z = _sorted(freq, Z)
    n = len(f)
    if n < 9:
        return f, z, 0
    if window is None:
        window = _default_window(n)
    lnf = np.log(f)
    mask, re_s, im_s = _detect(lnf, z, window, sigma)
    if not mask.any():
        return f, z, 0
    zc = z.copy()
    zc[mask] = re_s[mask] + 1j * im_s[mask]
    return f, zc, int(mask.sum())


def clean_spectrum(freq, Z, mode="default", window=None, sigma=4.0):
    """
    Apply a preprocessing mode to a spectrum.

    Parameters
    ----------
    mode : {'default', 'remove', 'correct'}
        'default' returns the data unchanged.
    window, sigma : see :func:`find_outliers`.

    Returns
    -------
    (freq, Z, n_affected, message)
        ``n_affected`` is 0 for 'default', otherwise the number of points
        removed or corrected.
    """
    if mode == "remove":
        f, z, n = remove_outliers(freq, Z, window, sigma)
        return f, z, n, f"{n} outlier(s) removed"
    if mode == "correct":
        f, z, n = correct_outliers(freq, Z, window, sigma)
        return f, z, n, f"{n} outlier(s) corrected"
    # default
    f, z = _sorted(freq, Z)
    return f, z, 0, "no preprocessing"
