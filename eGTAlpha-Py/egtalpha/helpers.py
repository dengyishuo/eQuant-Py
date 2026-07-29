"""Primitives / helper functions for GTJA Alpha factor formulas.

These NumPy-based utilities implement the operators used in the original GTJA formulas:

Core::
    DELAY, DELTA, RANK, TSRANK, TSMAX, TSMIN
Rolling::
    ROLLSUM, ROLLMEAN, ROLLSTD, ROLLCORR, ROLLCOV
Advanced::
    DECAYLINEAR, SMA_GT, HIGHDAY, LOWDAY, REGBETA, REGRESI

All primitives operate on 1-D NumPy arrays.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


# ─────────────────────────────────────────────────────────────────────────────
#  DELAY(x, d) — x lagged by d periods
# ─────────────────────────────────────────────────────────────────────────────
def DELAY(x: np.ndarray, d: int = 1) -> np.ndarray:
    """Lag *x* by *d* periods. Leading values are NaN."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    if d < len(x):
        out[d:] = x[:-d]
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  DELTA(x, d) — first difference: x - DELAY(x, d)
# ─────────────────────────────────────────────────────────────────────────────
def DELTA(x: np.ndarray, d: int = 1) -> np.ndarray:
    return x - DELAY(x, d)


# ─────────────────────────────────────────────────────────────────────────────
#  RANK(x) — cross-sectional rank (higher value → higher rank, average ties)
# ─────────────────────────────────────────────────────────────────────────────
def RANK(x: np.ndarray) -> np.ndarray:
    """Cross-sectional rank using average ties. NaN values remain NaN."""
    mask = np.isnan(x)
    out = np.full_like(x, np.nan, dtype=np.float64)
    valid = ~mask
    if valid.sum() > 0:
        out[valid] = rankdata(x[valid], method="average")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  TSRANK(x, n) — rolling time-series rank over last n periods
# ─────────────────────────────────────────────────────────────────────────────
def TSRANK(x: np.ndarray, n: int) -> np.ndarray:
    """Time-series rank over *n*-period rolling window."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(n - 1, len(x)):
        win = x[i - n + 1 : i + 1]
        mask = np.isnan(win)
        if mask.all():
            continue
        valid = ~mask
        r = np.full(n, np.nan)
        r[valid] = rankdata(win[valid], method="average")
        out[i] = r[-1]
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  TSMAX / TSMIN — rolling max / min
# ─────────────────────────────────────────────────────────────────────────────
def TSMAX(x: np.ndarray, n: int) -> np.ndarray:
    """Rolling maximum over *n* periods."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(n - 1, len(x)):
        win = x[i - n + 1 : i + 1]
        out[i] = np.nanmax(win) if np.any(~np.isnan(win)) else np.nan
    return out


def TSMIN(x: np.ndarray, n: int) -> np.ndarray:
    """Rolling minimum over *n* periods."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(n - 1, len(x)):
        win = x[i - n + 1 : i + 1]
        out[i] = np.nanmin(win) if np.any(~np.isnan(win)) else np.nan
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Rolling sum / mean / std
# ─────────────────────────────────────────────────────────────────────────────
def ROLLSUM(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    if n <= len(x):
        cs = np.nancumsum(np.where(np.isnan(x), 0.0, x))
        out[n - 1 :] = cs[n - 1 :] - np.concatenate([[0.0], cs[: len(cs) - n]])
        # Handle NaN windows
        for i in range(n - 1, len(x)):
            if np.all(np.isnan(x[i - n + 1 : i + 1])):
                out[i] = np.nan
    return out


def ROLLMEAN(x: np.ndarray, n: int) -> np.ndarray:
    s = ROLLSUM(x, n)
    cnt = ROLLSUM((~np.isnan(x)).astype(np.float64), n)
    out = s / cnt
    out[cnt == 0] = np.nan
    return out


def ROLLSTD(x: np.ndarray, n: int) -> np.ndarray:
    """Rolling standard deviation (ddof=1) over *n* periods."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(n - 1, len(x)):
        win = x[i - n + 1 : i + 1]
        mask = ~np.isnan(win)
        if mask.sum() > 1:
            out[i] = np.std(win[mask], ddof=1)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  ROLLCORR / ROLLCOV — rolling correlation / covariance
# ─────────────────────────────────────────────────────────────────────────────
def ROLLCORR(x: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(n - 1, len(x)):
        xi = x[i - n + 1 : i + 1]
        yi = y[i - n + 1 : i + 1]
        mask = ~np.isnan(xi) & ~np.isnan(yi)
        if mask.sum() > 1 and np.std(xi[mask]) > 0 and np.std(yi[mask]) > 0:
            out[i] = np.corrcoef(xi[mask], yi[mask])[0, 1]
    return out


def ROLLCOV(x: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(n - 1, len(x)):
        xi = x[i - n + 1 : i + 1]
        yi = y[i - n + 1 : i + 1]
        mask = ~np.isnan(xi) & ~np.isnan(yi)
        if mask.sum() > 1:
            out[i] = np.cov(xi[mask], yi[mask], ddof=1)[0, 1]
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  DECAYLINEAR(x, n) — linearly decaying weighted moving average
#     weights = n, n-1, ..., 1  (normalized)
# ─────────────────────────────────────────────────────────────────────────────
def DECAYLINEAR(x: np.ndarray, n: int) -> np.ndarray:
    w = np.arange(n, 0, -1, dtype=np.float64)
    w = w / w.sum()
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(n - 1, len(x)):
        win = x[i - n + 1 : i + 1]
        out[i] = np.nansum(win * w) / np.nansum(w[~np.isnan(win)])
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  SIGN(x) — sign of x
# ─────────────────────────────────────────────────────────────────────────────
def SIGN(x: np.ndarray) -> np.ndarray:
    return np.sign(x)


# ─────────────────────────────────────────────────────────────────────────────
#  SMA_GT(x, n, m) — Wilder's smoothed moving average
#     SMA_t = (m * x_t + (n - m) * SMA_{t-1}) / n
# ─────────────────────────────────────────────────────────────────────────────
def SMA_GT(x: np.ndarray, n: int, m: int = 2) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    # Find first n valid observations for initial SMA
    valid_idx = np.where(~np.isnan(x))[0]
    if len(valid_idx) < n:
        return out
    first_n = valid_idx[:n]
    start = first_n[-1]
    out[start] = np.mean(x[first_n])
    for i in range(start + 1, len(x)):
        if np.isnan(x[i]):
            out[i] = out[i - 1]
        else:
            out[i] = (m * x[i] + (n - m) * out[i - 1]) / n
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  SUMAC(x) — cumulative sum
# ─────────────────────────────────────────────────────────────────────────────
def SUMAC(x: np.ndarray) -> np.ndarray:
    return np.nancumsum(np.where(np.isnan(x), 0.0, x))


# ─────────────────────────────────────────────────────────────────────────────
#  ROLLPROD(x, n) — rolling product
# ─────────────────────────────────────────────────────────────────────────────
def ROLLPROD(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(n - 1, len(x)):
        win = x[i - n + 1 : i + 1]
        out[i] = np.nanprod(win) if np.any(~np.isnan(win)) else np.nan
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  ROLLCOUNT(condition, n) — rolling count of TRUE conditions
# ─────────────────────────────────────────────────────────────────────────────
def ROLLCOUNT(condition: np.ndarray, n: int) -> np.ndarray:
    return ROLLSUM(condition.astype(np.float64), n)


# ─────────────────────────────────────────────────────────────────────────────
#  ROLLSUMIF(x, n, condition) — rolling sum of x where condition is TRUE
# ─────────────────────────────────────────────────────────────────────────────
def ROLLSUMIF(x: np.ndarray, n: int, condition: np.ndarray) -> np.ndarray:
    return ROLLSUM(x * condition.astype(np.float64), n)


# ─────────────────────────────────────────────────────────────────────────────
#  HIGHDAY / LOWDAY — days since highest / lowest in n-period window
# ─────────────────────────────────────────────────────────────────────────────
def HIGHDAY(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(len(x)):
        start_i = max(0, i - n + 1)
        win = x[start_i : i + 1]
        if len(win) > 0 and np.any(~np.isnan(win)):
            out[i] = float(i - (start_i + np.nanargmax(win)))
    return out


def LOWDAY(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    for i in range(len(x)):
        start_i = max(0, i - n + 1)
        win = x[start_i : i + 1]
        if len(win) > 0 and np.any(~np.isnan(win)):
            out[i] = float(i - (start_i + np.nanargmin(win)))
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  REGBETA(y, x, n) — rolling OLS beta
# ─────────────────────────────────────────────────────────────────────────────
def REGBETA(y: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(y, np.nan, dtype=np.float64)
    for i in range(n - 1, len(y)):
        yi = y[i - n + 1 : i + 1]
        xi = x[i - n + 1 : i + 1]
        mask = ~np.isnan(yi) & ~np.isnan(xi)
        if mask.sum() > 1 and np.std(xi[mask]) > 0:
            X = np.column_stack([np.ones(mask.sum()), xi[mask]])
            try:
                beta = np.linalg.lstsq(X, yi[mask], rcond=None)[0][1]
                out[i] = beta
            except np.linalg.LinAlgError:
                pass
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  REGRESI(y, x, n) — rolling regression residual (last element)
# ─────────────────────────────────────────────────────────────────────────────
def REGRESI(y: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(y, np.nan, dtype=np.float64)
    for i in range(n - 1, len(y)):
        yi = y[i - n + 1 : i + 1]
        xi = x[i - n + 1 : i + 1]
        mask = ~np.isnan(yi) & ~np.isnan(xi)
        if mask.sum() > 1 and np.std(xi[mask]) > 0:
            X = np.column_stack([np.ones(mask.sum()), xi[mask]])
            try:
                coeff = np.linalg.lstsq(X, yi[mask], rcond=None)[0]
                y_hat = X @ coeff
                resid = yi[mask] - y_hat
                out[i] = resid[-1]
            except np.linalg.LinAlgError:
                pass
    return out


__all__ = [
    "DELAY", "DELTA", "RANK", "TSRANK", "TSMAX", "TSMIN",
    "ROLLSUM", "ROLLMEAN", "ROLLSTD", "ROLLCORR", "ROLLCOV",
    "DECAYLINEAR", "SIGN", "SMA_GT", "SUMAC",
    "ROLLPROD", "ROLLCOUNT", "ROLLSUMIF",
    "HIGHDAY", "LOWDAY", "REGBETA", "REGRESI",
]
