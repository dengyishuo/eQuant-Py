"""GTJA Alpha Factors #51 – #100.

Each function adds a single factor column (``gtja_NNN``) to a long-format
panel DataFrame.  All operators are imported from ``egtalpha.helpers`` and
each function imports only what it actually uses.
"""

from __future__ import annotations


def add_gtja_051(df, append: bool = True):
    """GTJA Alpha #051 — Price reversal via open/close crossover (Family B)."""
    from egtalpha.helpers import DELAY, ROLLSUM
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        dC = DELAY(C, 1)
        pos = C - np.maximum(O, dC)
        neg = np.minimum(O, dC) - C
        inner = np.where(C > dC, pos, neg)
        result = ROLLSUM(inner, 5)
        return result

    return _wrap_factor(df, "gtja_051", _compute, append=append)


def add_gtja_052(df, append: bool = True):
    """GTJA Alpha #052 — Open/close lead-lag rank sum (Family D)."""
    from egtalpha.helpers import DELAY, RANK
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        result = RANK(DELAY(O, 1) - DELAY(C, 1)) + RANK(DELAY(C, 1) - DELAY(O, 1))
        return result

    return _wrap_factor(df, "gtja_052", _compute, append=append)


def add_gtja_053(df, append: bool = True):
    """GTJA Alpha #053 — Inverse open/close rank correlation (Family A)."""
    from egtalpha.helpers import RANK, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        result = ROLLCORR(RANK(O), RANK(C), 20) * -1.0
        return result

    return _wrap_factor(df, "gtja_053", _compute, append=append)


def add_gtja_054(df, append: bool = True):
    """GTJA Alpha #054 — Volatility-adjusted mean-reversion (Family A)."""
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLSTD, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        term1 = -1.0 * RANK(ROLLSTD(C, 5)) + RANK(ROLLMEAN(C, 5) - ROLLMEAN(C, 20))
        term2 = ROLLCORR(RANK(C), RANK(V), 5)
        result = term1 * term2
        return result

    return _wrap_factor(df, "gtja_054", _compute, append=append)


def add_gtja_055(df, append: bool = True):
    """GTJA Alpha #055 — Inverse MA rank (Family E)."""
    from egtalpha.helpers import RANK, ROLLMEAN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (RANK(ROLLMEAN(C, 5) - ROLLMEAN(C, 20)) + RANK(ROLLMEAN(V, 5) - ROLLMEAN(V, 20))) * -1.0
        return result

    return _wrap_factor(df, "gtja_055", _compute, append=append)


def add_gtja_056(df, append: bool = True):
    """GTJA Alpha #056 — TSMAX/TSMIN of daily returns (Family C)."""
    from egtalpha.helpers import RANK, TSMAX, TSMIN, DELTA
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        chg = DELTA(C, 1)
        result = RANK(TSMAX(chg, 5)) + RANK(TSMIN(chg, 5)) * -1.0
        return result

    return _wrap_factor(df, "gtja_056", _compute, append=append)


def add_gtja_057(df, append: bool = True):
    """GTJA Alpha #057 — Inverse TSRANK of close position (Family C)."""
    from egtalpha.helpers import RANK, TSRANK
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        pos = (C - L) / (H - L + 1e-8)
        result = RANK(TSRANK(pos, 10)) * -1.0
        return result

    return _wrap_factor(df, "gtja_057", _compute, append=append)


def add_gtja_058(df, append: bool = True):
    """GTJA Alpha #058 — Inverse TSRANK of rank correlation (Family C)."""
    from egtalpha.helpers import RANK, TSRANK, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = TSRANK(ROLLCORR(RANK(C), RANK(V), 10), 10) * -1.0
        return result

    return _wrap_factor(df, "gtja_058", _compute, append=append)


def add_gtja_059(df, append: bool = True):
    """GTJA Alpha #059 — High TSMAX vs TSMIN rank (Family C)."""
    from egtalpha.helpers import RANK, TSMAX, TSMIN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        result = RANK(TSMAX(H, 5)) + RANK(TSMIN(H, 5)) * -1.0
        return result

    return _wrap_factor(df, "gtja_059", _compute, append=append)


def add_gtja_060(df, append: bool = True):
    """GTJA Alpha #060 — TSMIN-TSMAX of low-volume rank corr (Family C)."""
    from egtalpha.helpers import RANK, TSRANK, TSMAX, TSMIN, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        rc = RANK(ROLLCORR(RANK(L), RANK(V), 5))
        result = (TSMIN(rc, 10) - TSMAX(rc, 10)) * -1.0
        return result

    return _wrap_factor(df, "gtja_060", _compute, append=append)


def add_gtja_061(df, append: bool = True):
    """GTJA Alpha #061 — Inverse volume momentum correlation (Family A)."""
    from egtalpha.helpers import RANK, ROLLCORR, DELTA
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        V = sub["volume"].values.astype("float64")
        result = -1.0 * ROLLCORR(RANK(V), RANK(DELTA(V, 1)), 10)
        return result

    return _wrap_factor(df, "gtja_061", _compute, append=append)


def add_gtja_062(df, append: bool = True):
    """GTJA Alpha #062 — Delayed body-ratio reversal (Family D)."""
    from egtalpha.helpers import RANK, DELAY
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        ratio = (C - O) / (H - L + 1e-8)
        result = RANK(DELAY(ratio, 1)) * -1.0 + RANK(ratio)
        return result

    return _wrap_factor(df, "gtja_062", _compute, append=append)


def add_gtja_063(df, append: bool = True):
    """GTJA Alpha #063 — Decay-linear body * volume ratio (Family B)."""
    from egtalpha.helpers import RANK, ROLLMEAN, DECAYLINEAR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(DECAYLINEAR(H - O, 10)) * RANK(V / ROLLMEAN(V, 10))
        return result

    return _wrap_factor(df, "gtja_063", _compute, append=append)


def add_gtja_064(df, append: bool = True):
    """GTJA Alpha #064 — MA dev * rank corr (Family A)."""
    from egtalpha.helpers import RANK, ROLLSUM, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1.0 * RANK(ROLLSUM(C, 5) / 5.0 - C) * RANK(ROLLCORR(RANK(C), RANK(V), 10))
        return result

    return _wrap_factor(df, "gtja_064", _compute, append=append)


def add_gtja_065(df, append: bool = True):
    """GTJA Alpha #065 — High-vol mean corr * vol (Family A)."""
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLSTD, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(ROLLCORR(RANK(H), RANK(ROLLMEAN(V, 15)), 10)) * RANK(ROLLSTD(C, 15)) * -1.0
        return result

    return _wrap_factor(df, "gtja_065", _compute, append=append)


def add_gtja_066(df, append: bool = True):
    """GTJA Alpha #066 — Open vs MA divergence (Family E)."""
    from egtalpha.helpers import RANK, ROLLMEAN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = (
            RANK(O - ROLLMEAN(L, 5))
            + RANK(O - ROLLMEAN(H, 5))
            + RANK(O - ROLLMEAN(C, 5))
        )
        return result

    return _wrap_factor(df, "gtja_066", _compute, append=append)


def add_gtja_067(df, append: bool = True):
    """GTJA Alpha #067 — TSRANK * normalized vol (Family C)."""
    from egtalpha.helpers import RANK, TSRANK, TSMAX, TSMIN, ROLLSTD
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = RANK(TSRANK(C, 10)) * RANK(ROLLSTD(C, 10) / (TSMAX(H, 10) - TSMIN(L, 10) + 1e-8))
        return result

    return _wrap_factor(df, "gtja_067", _compute, append=append)


def add_gtja_068(df, append: bool = True):
    """GTJA Alpha #068 — Inverse TSRANK of high-vol rank corr (Family C)."""
    from egtalpha.helpers import RANK, TSRANK, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = TSRANK(ROLLCORR(RANK(H), RANK(V), 5), 10) * -1.0
        return result

    return _wrap_factor(df, "gtja_068", _compute, append=append)


def add_gtja_069(df, append: bool = True):
    """GTJA Alpha #069 — Inverse price position in 10-d range (Family C)."""
    from egtalpha.helpers import RANK, TSMAX, TSMIN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = RANK((C - TSMIN(L, 10)) / (TSMAX(H, 10) - TSMIN(L, 10) + 1e-8)) * -1.0
        return result

    return _wrap_factor(df, "gtja_069", _compute, append=append)


def add_gtja_070(df, append: bool = True):
    """GTJA Alpha #070 — Vol CV * body ratio (Family B)."""
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLSTD
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(ROLLSTD(V, 10) / ROLLMEAN(V, 10)) * RANK((C - O) / (H - L + 1e-8))
        return result

    return _wrap_factor(df, "gtja_070", _compute, append=append)


def add_gtja_071(df, append: bool = True):
    """GTJA Alpha #071 — Inverse MA dev * rank corr (Family A)."""
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (-1.0 * RANK(C - ROLLMEAN(C, 5))) * RANK(ROLLCORR(RANK(C), RANK(V), 10))
        return result

    return _wrap_factor(df, "gtja_071", _compute, append=append)


def add_gtja_072(df, append: bool = True):
    """GTJA Alpha #072 — Open vs multi-horizon MA divergence (Family E)."""
    from egtalpha.helpers import RANK, DELAY, ROLLMEAN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        result = (
            RANK(O - DELAY(C, 1))
            + RANK(O - ROLLMEAN(O, 5))
            + RANK(O - ROLLMEAN(O, 20))
        )
        return result

    return _wrap_factor(df, "gtja_072", _compute, append=append)


def add_gtja_073(df, append: bool = True):
    """GTJA Alpha #073 — Inverse body-return vs lagged vol rank corr (Family A)."""
    from egtalpha.helpers import RANK, DELAY, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1.0 * RANK(ROLLCORR(RANK(C - O), RANK(DELAY(V, 1)), 10))
        return result

    return _wrap_factor(df, "gtja_073", _compute, append=append)


def add_gtja_074(df, append: bool = True):
    """GTJA Alpha #074 — Low-vol MA corr * price-vol corr (Family A)."""
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(ROLLCORR(RANK(L), RANK(ROLLMEAN(V, 5)), 10)) * RANK(ROLLCORR(RANK(C), RANK(V), 5))
        return result

    return _wrap_factor(df, "gtja_074", _compute, append=append)


def add_gtja_075(df, append: bool = True):
    """GTJA Alpha #075 — Low-vol rank corr * vol (two -1 cancel) (Family A)."""
    from egtalpha.helpers import RANK, ROLLSTD, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(ROLLCORR(RANK(L), RANK(V), 10)) * RANK(ROLLSTD(C, 10))
        return result

    return _wrap_factor(df, "gtja_075", _compute, append=append)


def add_gtja_076(df, append: bool = True):
    """GTJA Alpha #076 — Inverse sign sum of price change (Family B)."""
    from egtalpha.helpers import RANK, DELAY, SIGN, ROLLSUM
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        result = RANK(ROLLSUM(SIGN(DELAY(C, 1) - C), 5)) * -1.0
        return result

    return _wrap_factor(df, "gtja_076", _compute, append=append)


def add_gtja_077(df, append: bool = True):
    """GTJA Alpha #077 — Drawdown from 20-d low * vol ratio (Family C)."""
    from egtalpha.helpers import RANK, TSMIN, ROLLMEAN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(TSMIN(C, 20) - C) * RANK(V / ROLLMEAN(V, 20))
        return result

    return _wrap_factor(df, "gtja_077", _compute, append=append)


def add_gtja_078(df, append: bool = True):
    """GTJA Alpha #078 — Inverse drawdown from 20-d high * vol ratio (Family C)."""
    from egtalpha.helpers import RANK, TSMAX, ROLLMEAN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(TSMAX(H, 20) - H) * RANK(V / ROLLMEAN(V, 20)) * -1.0
        return result

    return _wrap_factor(df, "gtja_078", _compute, append=append)


def add_gtja_079(df, append: bool = True):
    """GTJA Alpha #079 — Return sum * vol CV rank (Family B)."""
    from egtalpha.helpers import RANK, DELTA, ROLLSUM, ROLLSTD
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(ROLLSUM(DELTA(C, 1), 5)) * RANK(ROLLSTD(V, 5) / (V + 1e-8))
        return result

    return _wrap_factor(df, "gtja_079", _compute, append=append)


def add_gtja_080(df, append: bool = True):
    """GTJA Alpha #080 — Inverse rank corr * return vol (Family A)."""
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLSTD, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        R = sub["return"].values.astype("float64")
        result = -1.0 * RANK(ROLLCORR(RANK(C), RANK(ROLLMEAN(V, 10)), 10)) * RANK(ROLLSTD(R, 10))
        return result

    return _wrap_factor(df, "gtja_080", _compute, append=append)


def add_gtja_081(df, append: bool = True):
    """GTJA Alpha #081 — Body vs upper-shadow rank corr (Family A)."""
    from egtalpha.helpers import RANK, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        result = RANK(ROLLCORR(RANK(C - O), RANK(H - C), 10))
        return result

    return _wrap_factor(df, "gtja_081", _compute, append=append)


def add_gtja_082(df, append: bool = True):
    """GTJA Alpha #082 — Inverse open CV * rank corr (Family A)."""
    from egtalpha.helpers import RANK, ROLLSTD, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        result = RANK(ROLLSTD(O, 5) / (O + 1e-8)) * RANK(ROLLCORR(RANK(O), RANK(C), 10)) * -1.0
        return result

    return _wrap_factor(df, "gtja_082", _compute, append=append)


def add_gtja_083(df, append: bool = True):
    """GTJA Alpha #083 — Inverse TSRANK of vol rank delta (Family C)."""
    from egtalpha.helpers import RANK, TSRANK, DELTA
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        V = sub["volume"].values.astype("float64")
        result = TSRANK(DELTA(RANK(V), 1), 5) * -1.0
        return result

    return _wrap_factor(df, "gtja_083", _compute, append=append)


def add_gtja_084(df, append: bool = True):
    """GTJA Alpha #084 — Range rank * volume ratio rank (Family B)."""
    from egtalpha.helpers import RANK, TSMAX, TSMIN, ROLLMEAN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(TSMAX(H, 10) - TSMIN(L, 10)) * RANK(V / ROLLMEAN(V, 10))
        return result

    return _wrap_factor(df, "gtja_084", _compute, append=append)


def add_gtja_085(df, append: bool = True):
    """GTJA Alpha #085 — Inverse low autocorrelation rank (Family A)."""
    from egtalpha.helpers import RANK, DELAY, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        L = sub["low"].values.astype("float64")
        result = RANK(ROLLCORR(RANK(L), RANK(DELAY(L, 1)), 5)) * -1.0
        return result

    return _wrap_factor(df, "gtja_085", _compute, append=append)


def add_gtja_086(df, append: bool = True):
    """GTJA Alpha #086 — Range change rank (Family B)."""
    from egtalpha.helpers import RANK, DELAY, TSMAX, TSMIN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        rng = TSMAX(H, 10) - TSMIN(L, 10)
        result = RANK(rng) * -1.0 + RANK(DELAY(rng, 10) - rng)
        return result

    return _wrap_factor(df, "gtja_086", _compute, append=append)


def add_gtja_087(df, append: bool = True):
    """GTJA Alpha #087 — Inverse VWAP dev * vol ratio (Family D)."""
    from egtalpha.helpers import RANK, ROLLMEAN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        W = sub["vwap"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1.0 * RANK(C - W) * RANK(V / ROLLMEAN(V, 5))
        return result

    return _wrap_factor(df, "gtja_087", _compute, append=append)


def add_gtja_088(df, append: bool = True):
    """GTJA Alpha #088 — Inverse TSRANK of open-vol MA rank corr (Family C)."""
    from egtalpha.helpers import RANK, TSRANK, ROLLMEAN, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = TSRANK(ROLLCORR(RANK(O), RANK(ROLLMEAN(V, 20)), 5), 10) * -1.0
        return result

    return _wrap_factor(df, "gtja_088", _compute, append=append)


def add_gtja_089(df, append: bool = True):
    """GTJA Alpha #089 — Inverse TSRANK of low autocorrelation (Family C)."""
    from egtalpha.helpers import RANK, TSRANK, DELAY, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        L = sub["low"].values.astype("float64")
        result = TSRANK(ROLLCORR(RANK(L), RANK(DELAY(L, 1)), 15), 5) * -1.0
        return result

    return _wrap_factor(df, "gtja_089", _compute, append=append)


def add_gtja_090(df, append: bool = True):
    """GTJA Alpha #090 — Return delta * lagged return delta rank corr (Family A)."""
    from egtalpha.helpers import RANK, DELAY, DELTA, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        result = RANK(ROLLCORR(RANK(DELTA(C, 1)), RANK(DELTA(DELAY(C, 1), 1)), 15))
        return result

    return _wrap_factor(df, "gtja_090", _compute, append=append)


def add_gtja_091(df, append: bool = True):
    """GTJA Alpha #091 — Inverse TSMAX of vol-price rank corr (Family C)."""
    from egtalpha.helpers import RANK, TSMAX, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1.0 * RANK(TSMAX(ROLLCORR(RANK(V), RANK(C), 15), 5))
        return result

    return _wrap_factor(df, "gtja_091", _compute, append=append)


def add_gtja_092(df, append: bool = True):
    """GTJA Alpha #092 — Inverse rank corr * body delta (Family A)."""
    from egtalpha.helpers import RANK, DELTA, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        result = RANK(ROLLCORR(RANK(O), RANK(C), 20)) * RANK(DELTA(C - O, 1)) * -1.0
        return result

    return _wrap_factor(df, "gtja_092", _compute, append=append)


def add_gtja_093(df, append: bool = True):
    """GTJA Alpha #093 — Inverse vol TSRANK * vol delta (Family C)."""
    from egtalpha.helpers import RANK, TSRANK, DELTA
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        V = sub["volume"].values.astype("float64")
        result = -1.0 * RANK(TSRANK(V, 10)) * RANK(DELTA(V, 1))
        return result

    return _wrap_factor(df, "gtja_093", _compute, append=append)


def add_gtja_094(df, append: bool = True):
    """GTJA Alpha #094 — Inverse MA dev * high-vol rank corr (Family A)."""
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (-1.0 * RANK(C - ROLLMEAN(C, 5))) * RANK(ROLLCORR(RANK(H), RANK(V), 5))
        return result

    return _wrap_factor(df, "gtja_094", _compute, append=append)


def add_gtja_095(df, append: bool = True):
    """GTJA Alpha #095 — Inverse price position * vol ratio (Family B)."""
    from egtalpha.helpers import RANK, TSMAX, TSMIN, ROLLMEAN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        pos = (C - TSMIN(L, 20)) / (TSMAX(H, 20) - TSMIN(L, 20) + 1e-8)
        result = (-1.0 * RANK(pos)) * RANK(V / ROLLMEAN(V, 20))
        return result

    return _wrap_factor(df, "gtja_095", _compute, append=append)


def add_gtja_096(df, append: bool = True):
    """GTJA Alpha #096 — Inverse body vol * vol ratio (Family B)."""
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLSTD
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(ROLLSTD(C - O, 5)) * RANK(V / ROLLMEAN(V, 20)) * -1.0
        return result

    return _wrap_factor(df, "gtja_096", _compute, append=append)


def add_gtja_097(df, append: bool = True):
    """GTJA Alpha #097 — Decay-linear heikin-ashi ratio * vol ratio (Family D)."""
    from egtalpha.helpers import RANK, ROLLMEAN, DECAYLINEAR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(DECAYLINEAR((C - L) - (H - C), 5)) * RANK(V / ROLLMEAN(V, 5))
        return result

    return _wrap_factor(df, "gtja_097", _compute, append=append)


def add_gtja_098(df, append: bool = True):
    """GTJA Alpha #098 — Inverse TSMAX-TSMIN of close (Family C)."""
    from egtalpha.helpers import RANK, TSMAX, TSMIN
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        result = RANK(TSMAX(C, 3) - C) * RANK(TSMIN(C, 3) - C) * -1.0
        return result

    return _wrap_factor(df, "gtja_098", _compute, append=append)


def add_gtja_099(df, append: bool = True):
    """GTJA Alpha #099 — Inverse MA delta rank corr * vol (Family A)."""
    from egtalpha.helpers import RANK, DELAY, DELTA, ROLLSUM, ROLLSTD, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        sc5 = ROLLSUM(C, 5)
        sv5 = ROLLSUM(V, 5)
        corr_term = ROLLCORR(RANK(DELTA(sc5, 5)), RANK(DELTA(sv5, 5)), 10)
        result = (-1.0 * RANK(corr_term)) * RANK(ROLLSTD(C, 10))
        return result

    return _wrap_factor(df, "gtja_099", _compute, append=append)


def add_gtja_100(df, append: bool = True):
    """GTJA Alpha #100 — Inverse rank corr * return vol (Family A)."""
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLSTD, ROLLCORR
    import numpy as np
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        R = sub["return"].values.astype("float64")
        result = RANK(ROLLCORR(RANK(C), RANK(ROLLMEAN(V, 20)), 5)) * RANK(ROLLSTD(R, 20)) * -1.0
        return result

    return _wrap_factor(df, "gtja_100", _compute, append=append)
