"""Guotai Junan Alpha Factors #131 — #191.
Each function takes a long-format panel DataFrame and returns it with a new factor column.
"""

from __future__ import annotations

import numpy as np
from egtalpha._panel import _wrap_factor


# =============================================================================
# Factor #131
# =============================================================================
def add_gtja_131(df, append: bool = True):
    """GTJA Alpha #131 — Rank Delta VWAP to the power of TSRank of Corr (Family A)."""
    from egtalpha.helpers import DELTA, RANK, TSRANK, ROLLMEAN, ROLLCORR
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        W = sub["vwap"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        base = RANK(DELTA(W, 1))
        exponent = TSRANK(ROLLCORR(C, ROLLMEAN(V, 50), 18), 18)
        result = np.power(base, exponent)
        return result

    return _wrap_factor(df, "gtja_131", _compute, append=append)


# =============================================================================
# Factor #132
# =============================================================================
def add_gtja_132(df, append: bool = True):
    """GTJA Alpha #132 — Mean Amount 20 (Family B)."""
    from egtalpha.helpers import ROLLMEAN
    import numpy as np

    def _compute(sub):
        A = sub["amount"].values.astype("float64")
        result = ROLLMEAN(A, 20)
        return result

    return _wrap_factor(df, "gtja_132", _compute, append=append)


# =============================================================================
# Factor #133
# =============================================================================
def add_gtja_133(df, append: bool = True):
    """GTJA Alpha #133 — High/Low Day Ratio (Family C)."""
    from egtalpha.helpers import HIGHDAY, LOWDAY
    import numpy as np

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = ((20 - HIGHDAY(H, 20)) / 20) * 100 - ((20 - LOWDAY(L, 20)) / 20) * 100
        return result

    return _wrap_factor(df, "gtja_133", _compute, append=append)


# =============================================================================
# Factor #134
# =============================================================================
def add_gtja_134(df, append: bool = True):
    """GTJA Alpha #134 — 12-Day Return × Volume (Family B)."""
    from egtalpha.helpers import DELAY
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (C - DELAY(C, 12)) / np.maximum(np.abs(DELAY(C, 12)), 1e-8) * V
        return result

    return _wrap_factor(df, "gtja_134", _compute, append=append)


# =============================================================================
# Factor #135
# =============================================================================
def add_gtja_135(df, append: bool = True):
    """GTJA Alpha #135 — SMA of 20-Day Return Ratio (Family E)."""
    from egtalpha.helpers import DELAY, SMA_GT
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        result = SMA_GT(DELAY(C / np.maximum(DELAY(C, 20), 1e-8), 1), 20, 1)
        return result

    return _wrap_factor(df, "gtja_135", _compute, append=append)


# =============================================================================
# Factor #136
# =============================================================================
def add_gtja_136(df, append: bool = True):
    """GTJA Alpha #136 — Neg Rank Delta Ret × Corr Open Volume (Family A)."""
    from egtalpha.helpers import DELTA, RANK, ROLLCORR
    import numpy as np

    def _compute(sub):
        R = sub["return"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (-1 * RANK(DELTA(R, 3))) * ROLLCORR(O, V, 10)
        return result

    return _wrap_factor(df, "gtja_136", _compute, append=append)


# =============================================================================
# Factor #137
# =============================================================================
def add_gtja_137(df, append: bool = True):
    """GTJA Alpha #137 — Simplified Swing Index (Family D)."""
    from egtalpha.helpers import DELAY
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        num = 16 * (C - DELAY(C, 1) + (C - O) / 2 + DELAY(C, 1) - DELAY(O, 1))
        den = np.maximum(np.maximum(np.abs(H - DELAY(C, 1)), np.abs(L - DELAY(C, 1))), 1e-8)
        scale = np.maximum(np.abs(H - DELAY(C, 1)), np.abs(L - DELAY(C, 1)))
        result = (num / den) * scale
        return result

    return _wrap_factor(df, "gtja_137", _compute, append=append)


# =============================================================================
# Factor #138
# =============================================================================
def add_gtja_138(df, append: bool = True):
    """GTJA Alpha #138 — Complex Nested Rank/Corr (Family A)."""
    from egtalpha.helpers import (
        DELTA, RANK, TSRANK, DECAYLINEAR, ROLLCORR, ROLLMEAN,
    )
    import numpy as np

    def _compute(sub):
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        W = sub["vwap"].values.astype("float64")
        tsr_low = TSRANK(L, 8)
        tsr_vol60 = TSRANK(ROLLMEAN(V, 60), 17)
        corr_5 = ROLLCORR(tsr_low, tsr_vol60, 5)
        tsr_19 = TSRANK(corr_5, 19)
        decay_16 = DECAYLINEAR(tsr_19, 16)
        tsr_decay_7 = TSRANK(decay_16, 7)
        low70_vwap30 = L * 0.7 + W * 0.3
        delta_3 = DELTA(low70_vwap30, 3)
        decay_20 = DECAYLINEAR(delta_3, 20)
        rank_decay = RANK(decay_20)
        result = (rank_decay - tsr_decay_7) * -1
        return result

    return _wrap_factor(df, "gtja_138", _compute, append=append)


# =============================================================================
# Factor #139
# =============================================================================
def add_gtja_139(df, append: bool = True):
    """GTJA Alpha #139 — Neg Corr Open Volume (Family A)."""
    from egtalpha.helpers import ROLLCORR
    import numpy as np

    def _compute(sub):
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * ROLLCORR(O, V, 10)
        return result

    return _wrap_factor(df, "gtja_139", _compute, append=append)


# =============================================================================
# Factor #140
# =============================================================================
def add_gtja_140(df, append: bool = True):
    """GTJA Alpha #140 — Min of Two Ranked Decay Signals (Family A)."""
    from egtalpha.helpers import (
        RANK, TSRANK, DECAYLINEAR, ROLLCORR, ROLLMEAN,
    )
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        rank_sum = RANK(O) + RANK(L) - RANK(H) - RANK(C)
        term1 = RANK(DECAYLINEAR(rank_sum, 8))
        inner_corr = ROLLCORR(TSRANK(C, 8), TSRANK(ROLLMEAN(V, 60), 20), 8)
        term2 = TSRANK(DECAYLINEAR(inner_corr, 7), 3)
        result = np.minimum(term1, term2)
        return result

    return _wrap_factor(df, "gtja_140", _compute, append=append)


# =============================================================================
# Factor #141
# =============================================================================
def add_gtja_141(df, append: bool = True):
    """GTJA Alpha #141 — Neg Rank Corr High and Mean Volume (Family A)."""
    from egtalpha.helpers import RANK, ROLLCORR, ROLLMEAN
    import numpy as np

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(ROLLCORR(RANK(H), RANK(ROLLMEAN(V, 15)), 9)) * -1
        return result

    return _wrap_factor(df, "gtja_141", _compute, append=append)


# =============================================================================
# Factor #142
# =============================================================================
def add_gtja_142(df, append: bool = True):
    """GTJA Alpha #142 — Triple Rank Product (Family B)."""
    from egtalpha.helpers import DELTA, RANK, TSRANK, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        term1 = -1 * RANK(TSRANK(C, 10))
        term2 = RANK(DELTA(DELTA(C, 1), 1))
        term3 = RANK(TSRANK(V / np.maximum(ROLLMEAN(V, 20), 1e-8), 5))
        result = term1 * term2 * term3
        return result

    return _wrap_factor(df, "gtja_142", _compute, append=append)


# =============================================================================
# Factor #143
# =============================================================================
def add_gtja_143(df, append: bool = True):
    """GTJA Alpha #143 — Up-Day Return Ratio (Family D)."""
    from egtalpha.helpers import DELAY
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        result = np.where(
            C > DELAY(C, 1),
            (C - DELAY(C, 1)) / np.maximum(np.abs(DELAY(C, 1)), 1e-8),
            0.0,
        )
        return result

    return _wrap_factor(df, "gtja_143", _compute, append=append)


# =============================================================================
# Factor #144
# =============================================================================
def add_gtja_144(df, append: bool = True):
    """GTJA Alpha #144 — Conditional Sum of Abs Return / Amount (Family B)."""
    from egtalpha.helpers import DELAY, ROLLSUMIF, ROLLCOUNT
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        A = sub["amount"].values.astype("float64")
        cond = C < DELAY(C, 1)
        abs_ret_ratio = np.abs(C / np.maximum(DELAY(C, 1), 1e-8) - 1) / np.maximum(A, 1e-8)
        result = ROLLSUMIF(abs_ret_ratio, 20, cond) / np.maximum(ROLLCOUNT(cond, 20), 1e-8)
        return result

    return _wrap_factor(df, "gtja_144", _compute, append=append)


# =============================================================================
# Factor #145
# =============================================================================
def add_gtja_145(df, append: bool = True):
    """GTJA Alpha #145 — Volume Moving Average Crossover (Family B)."""
    from egtalpha.helpers import ROLLMEAN
    import numpy as np

    def _compute(sub):
        V = sub["volume"].values.astype("float64")
        result = (ROLLMEAN(V, 9) - ROLLMEAN(V, 26)) / np.maximum(ROLLMEAN(V, 12), 1e-8) * 100
        return result

    return _wrap_factor(df, "gtja_145", _compute, append=append)


# =============================================================================
# Factor #146
# =============================================================================
def add_gtja_146(df, append: bool = True):
    """GTJA Alpha #146 — Normalized Deviation Oscillator (Family E)."""
    from egtalpha.helpers import DELAY, SMA_GT, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        r = (C - DELAY(C, 1)) / np.maximum(DELAY(C, 1), 1e-8)
        sma_r = SMA_GT(r, 61, 2)
        dev = r - sma_r
        result = ROLLMEAN(dev, 20) * dev / np.maximum(SMA_GT(dev ** 2, 60), 1e-8)
        return result

    return _wrap_factor(df, "gtja_146", _compute, append=append)


# =============================================================================
# Factor #147
# =============================================================================
def add_gtja_147(df, append: bool = True):
    """GTJA Alpha #147 — Regression Beta of Mean Close on Sequence (Family E)."""
    from egtalpha.helpers import REGBETA, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        seq = np.tile(np.arange(1, 13, dtype="float64"), (len(C) // 12) + 1)[: len(C)]
        result = REGBETA(ROLLMEAN(C, 12), seq, 12)
        return result

    return _wrap_factor(df, "gtja_147", _compute, append=append)


# =============================================================================
# Factor #148
# =============================================================================
def add_gtja_148(df, append: bool = True):
    """GTJA Alpha #148 — Rank Corr vs Open Range Comparison (Family A)."""
    from egtalpha.helpers import RANK, ROLLCORR, ROLLMEAN, ROLLSUM, TSMIN
    import numpy as np

    def _compute(sub):
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        corr_term = RANK(ROLLCORR(O, ROLLSUM(ROLLMEAN(V, 60), 9), 6))
        open_range = RANK(O - TSMIN(O, 14))
        result = np.where(corr_term < open_range, 1.0, 0.0) * -1
        return result

    return _wrap_factor(df, "gtja_148", _compute, append=append)


# =============================================================================
# Factor #149
# =============================================================================
def add_gtja_149(df, append: bool = True):
    """GTJA Alpha #149 — Simplified Down-Beta (Family F)."""
    from egtalpha.helpers import DELAY, ROLLSUM, ROLLCOUNT
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        daily_ret = C / np.maximum(DELAY(C, 1), 1e-8) - 1
        is_down = C < DELAY(C, 1)
        down_ret = np.where(is_down, daily_ret, 0.0)
        result = ROLLSUM(down_ret, 60) / np.maximum(ROLLCOUNT(is_down, 60), 1e-8)
        return result

    return _wrap_factor(df, "gtja_149", _compute, append=append)


# =============================================================================
# Factor #150
# =============================================================================
def add_gtja_150(df, append: bool = True):
    """GTJA Alpha #150 — Typical Price × Volume (Family B)."""
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (C + H + L) / 3 * V
        return result

    return _wrap_factor(df, "gtja_150", _compute, append=append)


# =============================================================================
# Factor #151
# =============================================================================
def add_gtja_151(df, append: bool = True):
    """GTJA Alpha #151 — SMA of 20-Day Price Change (Family E)."""
    from egtalpha.helpers import DELAY, SMA_GT
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        result = SMA_GT(C - DELAY(C, 20), 20, 1)
        return result

    return _wrap_factor(df, "gtja_151", _compute, append=append)


# =============================================================================
# Factor #152
# =============================================================================
def add_gtja_152(df, append: bool = True):
    """GTJA Alpha #152 — MACD-like Smoothed Ratio Signal (Family E)."""
    from egtalpha.helpers import DELAY, SMA_GT, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        ratio = C / np.maximum(DELAY(C, 9), 1e-8)
        delayed = DELAY(ratio, 1)
        sma9 = SMA_GT(delayed, 9, 1)
        sma9_delayed = DELAY(sma9, 1)
        dif = ROLLMEAN(sma9_delayed, 12) - ROLLMEAN(sma9_delayed, 26)
        result = SMA_GT(dif, 9, 1)
        return result

    return _wrap_factor(df, "gtja_152", _compute, append=append)


# =============================================================================
# Factor #153
# =============================================================================
def add_gtja_153(df, append: bool = True):
    """GTJA Alpha #153 — Multi-Period MA Average (Family E)."""
    from egtalpha.helpers import ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        result = (ROLLMEAN(C, 3) + ROLLMEAN(C, 6) + ROLLMEAN(C, 12) + ROLLMEAN(C, 24)) / 4
        return result

    return _wrap_factor(df, "gtja_153", _compute, append=append)


# =============================================================================
# Factor #154
# =============================================================================
def add_gtja_154(df, append: bool = True):
    """GTJA Alpha #154 — VWAP Range vs Corr Boolean (Family A)."""
    from egtalpha.helpers import TSMIN, ROLLCORR, ROLLMEAN
    import numpy as np

    def _compute(sub):
        W = sub["vwap"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        cond = (W - TSMIN(W, 16)) < ROLLCORR(W, ROLLMEAN(V, 180), 18)
        result = np.where(cond, 1.0, 0.0)
        return result

    return _wrap_factor(df, "gtja_154", _compute, append=append)


# =============================================================================
# Factor #155
# =============================================================================
def add_gtja_155(df, append: bool = True):
    """GTJA Alpha #155 — Volume MACD (Family B)."""
    from egtalpha.helpers import SMA_GT
    import numpy as np

    def _compute(sub):
        V = sub["volume"].values.astype("float64")
        d = SMA_GT(V, 13, 2) - SMA_GT(V, 27, 2)
        result = d - SMA_GT(d, 10, 2)
        return result

    return _wrap_factor(df, "gtja_155", _compute, append=append)


# =============================================================================
# Factor #156
# =============================================================================
def add_gtja_156(df, append: bool = True):
    """GTJA Alpha #156 — Neg Max of Two Decay VWAP Ranks (Family B)."""
    from egtalpha.helpers import RANK, DELTA, DECAYLINEAR, DELAY
    import numpy as np

    def _compute(sub):
        W = sub["vwap"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        price_mix = O * 0.15 + L * 0.85
        term1 = RANK(DECAYLINEAR(DELTA(W, 5), 3))
        term2 = RANK(DECAYLINEAR(
            DELTA(price_mix, 2) / np.maximum(DELAY(price_mix, 2), 1e-8) * -1, 3
        ))
        result = np.maximum(term1, term2) * -1
        return result

    return _wrap_factor(df, "gtja_156", _compute, append=append)


# =============================================================================
# Factor #157
# =============================================================================
def add_gtja_157(df, append: bool = True):
    """GTJA Alpha #157 — Complex Log-Rank Accumulation (Family C)."""
    from egtalpha.helpers import (
        DELTA, DELAY, RANK, TSRANK, TSMIN, ROLLSUM, ROLLPROD, LOG,
    )
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        R = sub["return"].values.astype("float64")
        rank_inner = RANK(RANK(-1 * RANK(DELTA(C - 1, 5))))
        tsmin_inner = TSMIN(rank_inner, 2)
        sum_inner = ROLLSUM(tsmin_inner, 1)
        log_sum = LOG(sum_inner)
        rank_log = RANK(RANK(log_sum))
        prod_5 = np.minimum(rank_log, 5.0)
        tsr = TSRANK(DELAY(-1 * R, 6), 5)
        result = prod_5 + tsr
        return result

    return _wrap_factor(df, "gtja_157", _compute, append=append)


# =============================================================================
# Factor #158
# =============================================================================
def add_gtja_158(df, append: bool = True):
    """GTJA Alpha #158 — High-Low Range vs SMA Close (Family E)."""
    from egtalpha.helpers import SMA_GT
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        sma15 = SMA_GT(C, 15, 2)
        result = ((H - sma15) - (L - sma15)) / np.maximum(C, 1e-8)
        return result

    return _wrap_factor(df, "gtja_158", _compute, append=append)


# =============================================================================
# Factor #159
# =============================================================================
def add_gtja_159(df, append: bool = True):
    """GTJA Alpha #159 — Multi-Period Stochastic (Family D)."""
    from egtalpha.helpers import TSMIN, TSMAX
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        stoch6 = (C - TSMIN(L, 6)) / np.maximum(TSMAX(H, 6) - TSMIN(L, 6), 1e-8)
        stoch12 = (C - TSMIN(L, 12)) / np.maximum(TSMAX(H, 12) - TSMIN(L, 12), 1e-8)
        stoch24 = (C - TSMIN(L, 24)) / np.maximum(TSMAX(H, 24) - TSMIN(L, 24), 1e-8)
        result = (stoch6 * 12 * 24 + stoch12 * 6 * 24 + stoch24 * 6 * 12) / (
            6 * 12 + 6 * 24 + 12 * 24
        ) * 100
        return result

    return _wrap_factor(df, "gtja_159", _compute, append=append)


# =============================================================================
# Factor #160
# =============================================================================
def add_gtja_160(df, append: bool = True):
    """GTJA Alpha #160 — SMA of Down-Day Std Dev (Family D)."""
    from egtalpha.helpers import DELAY, ROLLSTD, SMA_GT
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        cond_std = np.where(C <= DELAY(C, 1), ROLLSTD(C, 20), 0.0)
        result = SMA_GT(cond_std, 20, 1)
        return result

    return _wrap_factor(df, "gtja_160", _compute, append=append)


# =============================================================================
# Factor #161
# =============================================================================
def add_gtja_161(df, append: bool = True):
    """GTJA Alpha #161 — Average True Range 12-day (Family D)."""
    from egtalpha.helpers import DELAY, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        tr = np.maximum(
            np.maximum(H - L, np.abs(DELAY(C, 1) - H)),
            np.abs(DELAY(C, 1) - L),
        )
        result = ROLLMEAN(tr, 12)
        return result

    return _wrap_factor(df, "gtja_161", _compute, append=append)


# =============================================================================
# Factor #162
# =============================================================================
def add_gtja_162(df, append: bool = True):
    """GTJA Alpha #162 — Normalized RSI (Family E)."""
    from egtalpha.helpers import DELAY, SMA_GT, TSMIN, TSMAX
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        up = np.maximum(C - DELAY(C, 1), 0)
        dn = np.abs(C - DELAY(C, 1))
        rsi_raw = SMA_GT(up, 12, 1) / np.maximum(SMA_GT(dn, 12, 1), 1e-8) * 100
        result = (rsi_raw - TSMIN(rsi_raw, 12)) / np.maximum(
            TSMAX(rsi_raw, 12) - TSMIN(rsi_raw, 12), 1e-8
        )
        return result

    return _wrap_factor(df, "gtja_162", _compute, append=append)


# =============================================================================
# Factor #163
# =============================================================================
def add_gtja_163(df, append: bool = True):
    """GTJA Alpha #163 — Rank of Neg Ret × Volume × VWAP × High-Close (Family B)."""
    from egtalpha.helpers import RANK, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        R = sub["return"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        W = sub["vwap"].values.astype("float64")
        result = RANK(((-1 * R) * ROLLMEAN(V, 20)) * W * (H - C))
        return result

    return _wrap_factor(df, "gtja_163", _compute, append=append)


# =============================================================================
# Factor #164
# =============================================================================
def add_gtja_164(df, append: bool = True):
    """GTJA Alpha #164 — Inverse Gain Oscillator (Family D)."""
    from egtalpha.helpers import DELAY, SMA_GT, TSMIN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        inv_g = np.where(
            C > DELAY(C, 1), 1.0 / np.maximum(C - DELAY(C, 1), 1e-8), 1.0
        )
        norm = (inv_g - TSMIN(inv_g, 12)) / np.maximum(H - L, 1e-8) * 100
        result = SMA_GT(norm, 13, 2)
        return result

    return _wrap_factor(df, "gtja_164", _compute, append=append)


# =============================================================================
# Factor #165
# =============================================================================
def add_gtja_165(df, append: bool = True):
    """GTJA Alpha #165 — Cumulative Deviation Range / Std 48-day (Family E)."""
    from egtalpha.helpers import ROLLMEAN, ROLLSTD, SUMAC
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        dev = C - ROLLMEAN(C, 48)
        cum_dev = SUMAC(dev)
        result = (np.fmax.accumulate(cum_dev) - np.fmin.accumulate(cum_dev)) / np.maximum(
            ROLLSTD(C, 48), 1e-8
        )
        return result

    return _wrap_factor(df, "gtja_165", _compute, append=append)


# =============================================================================
# Factor #166
# =============================================================================
def add_gtja_166(df, append: bool = True):
    """GTJA Alpha #166 — Return Skewness 20-day (Family E)."""
    from egtalpha.helpers import DELAY, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        r = C / np.maximum(DELAY(C, 1), 1e-8) - 1
        ret_mean = ROLLMEAN(r, 20)
        ret_dev = r - ret_mean
        m3 = ROLLMEAN(ret_dev ** 3, 20)
        m2 = ROLLMEAN(ret_dev ** 2, 20)
        result = m3 / np.maximum(m2 ** (3 / 2), 1e-8)
        return result

    return _wrap_factor(df, "gtja_166", _compute, append=append)


# =============================================================================
# Factor #167
# =============================================================================
def add_gtja_167(df, append: bool = True):
    """GTJA Alpha #167 — Rolling Sum of Positive Daily Changes (Family D)."""
    from egtalpha.helpers import DELAY, ROLLSUM
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        result = ROLLSUM(np.maximum(C - DELAY(C, 1), 0), 12)
        return result

    return _wrap_factor(df, "gtja_167", _compute, append=append)


# =============================================================================
# Factor #168
# =============================================================================
def add_gtja_168(df, append: bool = True):
    """GTJA Alpha #168 — Neg Volume Ratio (Family B)."""
    from egtalpha.helpers import ROLLMEAN
    import numpy as np

    def _compute(sub):
        V = sub["volume"].values.astype("float64")
        result = -1 * V / np.maximum(ROLLMEAN(V, 20), 1e-8)
        return result

    return _wrap_factor(df, "gtja_168", _compute, append=append)


# =============================================================================
# Factor #169
# =============================================================================
def add_gtja_169(df, append: bool = True):
    """GTJA Alpha #169 — MACD of Daily Changes (Family E)."""
    from egtalpha.helpers import DELAY, SMA_GT, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        r = C - DELAY(C, 1)
        sma9 = SMA_GT(r, 9, 1)
        sma9_d = DELAY(sma9, 1)
        macd = ROLLMEAN(sma9_d, 12) - ROLLMEAN(sma9_d, 26)
        result = SMA_GT(macd, 10, 1)
        return result

    return _wrap_factor(df, "gtja_169", _compute, append=append)


# =============================================================================
# Factor #170
# =============================================================================
def add_gtja_170(df, append: bool = True):
    """GTJA Alpha #170 — Rank Reciprocal Close × Volume Ratios (Family B)."""
    from egtalpha.helpers import RANK, DELAY, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        W = sub["vwap"].values.astype("float64")
        term1 = (RANK(1.0 / np.maximum(C, 1e-8)) * V) / np.maximum(ROLLMEAN(V, 20), 1e-8)
        term2 = (H * RANK(H - C)) / np.maximum(ROLLMEAN(H, 5), 1e-8)
        result = term1 * term2 - RANK(W - DELAY(W, 5))
        return result

    return _wrap_factor(df, "gtja_170", _compute, append=append)


# =============================================================================
# Factor #171
# =============================================================================
def add_gtja_171(df, append: bool = True):
    """GTJA Alpha #171 — Low-Close × Open^5 Ratio (Family B)."""
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = (-1 * ((L - C) * (O ** 5))) / np.maximum((C - H) * (C ** 5), 1e-8)
        return result

    return _wrap_factor(df, "gtja_171", _compute, append=append)


# =============================================================================
# Factor #172
# =============================================================================
def add_gtja_172(df, append: bool = True):
    """GTJA Alpha #172 — ADX 6-day (Family D)."""
    from egtalpha.helpers import DELAY, ROLLSUM, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        tr = np.maximum(
            np.maximum(H - L, np.abs(H - DELAY(C, 1))),
            np.abs(L - DELAY(C, 1)),
        )
        pdm = np.where(
            (H > DELAY(H, 1)) & (H - DELAY(H, 1) > DELAY(L, 1) - L),
            H - DELAY(H, 1),
            0.0,
        )
        ndm = np.where(
            (L < DELAY(L, 1)) & (DELAY(L, 1) - L > H - DELAY(H, 1)),
            DELAY(L, 1) - L,
            0.0,
        )
        tr14 = ROLLSUM(tr, 14)
        pdi = ROLLSUM(pdm, 14) / np.maximum(tr14, 1e-8) * 100
        ndi = ROLLSUM(ndm, 14) / np.maximum(tr14, 1e-8) * 100
        dx = np.abs(pdi - ndi) / np.maximum(pdi + ndi, 1e-8) * 100
        result = ROLLMEAN(dx, 6)
        return result

    return _wrap_factor(df, "gtja_172", _compute, append=append)


# =============================================================================
# Factor #173
# =============================================================================
def add_gtja_173(df, append: bool = True):
    """GTJA Alpha #173 — Triple SMA Nesting (Family E)."""
    from egtalpha.helpers import SMA_GT, LOG
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        sma1 = SMA_GT(C, 13, 2)
        sma2 = SMA_GT(sma1, 13, 2)
        sma3_log = SMA_GT(LOG(C), 13, 2)
        sma3 = SMA_GT(SMA_GT(sma3_log, 13, 2), 13, 2)
        result = 3 * sma1 - 2 * sma2 + sma3
        return result

    return _wrap_factor(df, "gtja_173", _compute, append=append)


# =============================================================================
# Factor #174
# =============================================================================
def add_gtja_174(df, append: bool = True):
    """GTJA Alpha #174 — SMA of Up-Day Std Dev (Family D)."""
    from egtalpha.helpers import DELAY, ROLLSTD, SMA_GT
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        cond_std = np.where(C > DELAY(C, 1), ROLLSTD(C, 20), 0.0)
        result = SMA_GT(cond_std, 20, 1)
        return result

    return _wrap_factor(df, "gtja_174", _compute, append=append)


# =============================================================================
# Factor #175
# =============================================================================
def add_gtja_175(df, append: bool = True):
    """GTJA Alpha #175 — Average True Range 6-day (Family D)."""
    from egtalpha.helpers import DELAY, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        tr = np.maximum(
            np.maximum(H - L, np.abs(DELAY(C, 1) - H)),
            np.abs(DELAY(C, 1) - L),
        )
        result = ROLLMEAN(tr, 6)
        return result

    return _wrap_factor(df, "gtja_175", _compute, append=append)


# =============================================================================
# Factor #176
# =============================================================================
def add_gtja_176(df, append: bool = True):
    """GTJA Alpha #176 — Corr of Stochastic Rank and Volume Rank (Family A)."""
    from egtalpha.helpers import RANK, TSMIN, TSMAX, ROLLCORR
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        stoch = (C - TSMIN(L, 12)) / np.maximum(TSMAX(H, 12) - TSMIN(L, 12), 1e-8)
        result = ROLLCORR(RANK(stoch), RANK(V), 6)
        return result

    return _wrap_factor(df, "gtja_176", _compute, append=append)


# =============================================================================
# Factor #177
# =============================================================================
def add_gtja_177(df, append: bool = True):
    """GTJA Alpha #177 — High Day Ratio (Family C)."""
    from egtalpha.helpers import HIGHDAY
    import numpy as np

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        result = ((20 - HIGHDAY(H, 20)) / 20) * 100
        return result

    return _wrap_factor(df, "gtja_177", _compute, append=append)


# =============================================================================
# Factor #178
# =============================================================================
def add_gtja_178(df, append: bool = True):
    """GTJA Alpha #178 — Daily Return × Volume (Family B)."""
    from egtalpha.helpers import DELAY
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (C - DELAY(C, 1)) / np.maximum(np.abs(DELAY(C, 1)), 1e-8) * V
        return result

    return _wrap_factor(df, "gtja_178", _compute, append=append)


# =============================================================================
# Factor #179
# =============================================================================
def add_gtja_179(df, append: bool = True):
    """GTJA Alpha #179 — Product of Two Corr Ranks (Family A)."""
    from egtalpha.helpers import RANK, ROLLCORR, ROLLMEAN
    import numpy as np

    def _compute(sub):
        W = sub["vwap"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = RANK(ROLLCORR(W, V, 4)) * RANK(
            ROLLCORR(RANK(L), RANK(ROLLMEAN(V, 50)), 12)
        )
        return result

    return _wrap_factor(df, "gtja_179", _compute, append=append)


# =============================================================================
# Factor #180
# =============================================================================
def add_gtja_180(df, append: bool = True):
    """GTJA Alpha #180 — Conditional TSRank × Sign or Neg Volume (Family B)."""
    from egtalpha.helpers import ROLLMEAN, TSRANK, DELTA, SIGN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = np.where(
            ROLLMEAN(V, 20) < V,
            (-1 * TSRANK(np.abs(DELTA(C, 7)), 60)) * SIGN(DELTA(C, 7)),
            -1 * V,
        )
        return result

    return _wrap_factor(df, "gtja_180", _compute, append=append)


# =============================================================================
# Factor #181
# =============================================================================
def add_gtja_181(df, append: bool = True):
    """GTJA Alpha #181 — Return Deviation Ratio (Family E)."""
    from egtalpha.helpers import DELAY, ROLLMEAN, ROLLSUM
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        r = C / np.maximum(DELAY(C, 1), 1e-8) - 1
        r_dev = r - ROLLMEAN(r, 20)
        result = ROLLSUM(r_dev ** 2, 20) / np.maximum(ROLLSUM(r_dev ** 3, 20), 1e-8)
        return result

    return _wrap_factor(df, "gtja_181", _compute, append=append)


# =============================================================================
# Factor #182
# =============================================================================
def add_gtja_182(df, append: bool = True):
    """GTJA Alpha #182 — Up-Day Proportion (Family F)."""
    from egtalpha.helpers import ROLLCOUNT
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        result = ROLLCOUNT(C > O, 20) / 20.0
        return result

    return _wrap_factor(df, "gtja_182", _compute, append=append)


# =============================================================================
# Factor #183
# =============================================================================
def add_gtja_183(df, append: bool = True):
    """GTJA Alpha #183 — Cumulative Deviation Range / Std 24-day (Family E)."""
    from egtalpha.helpers import ROLLMEAN, ROLLSTD, SUMAC
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        dev = C - ROLLMEAN(C, 24)
        cum_dev = SUMAC(dev)
        result = (np.fmax.accumulate(cum_dev) - np.fmin.accumulate(cum_dev)) / np.maximum(
            ROLLSTD(C, 24), 1e-8
        )
        return result

    return _wrap_factor(df, "gtja_183", _compute, append=append)


# =============================================================================
# Factor #184
# =============================================================================
def add_gtja_184(df, append: bool = True):
    """GTJA Alpha #184 — Rank Corr Delayed O-C + Rank O-C (Family A)."""
    from egtalpha.helpers import RANK, DELAY, ROLLCORR
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        result = RANK(ROLLCORR(DELAY(O - C, 1), C, 200)) + RANK(O - C)
        return result

    return _wrap_factor(df, "gtja_184", _compute, append=append)


# =============================================================================
# Factor #185
# =============================================================================
def add_gtja_185(df, append: bool = True):
    """GTJA Alpha #185 — Rank Neg Squared Open/Close Deviation (Family B)."""
    from egtalpha.helpers import RANK
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        result = RANK(-1 * ((1 - (O / np.maximum(C, 1e-8))) ** 2))
        return result

    return _wrap_factor(df, "gtja_185", _compute, append=append)


# =============================================================================
# Factor #186
# =============================================================================
def add_gtja_186(df, append: bool = True):
    """GTJA Alpha #186 — Smoothed DX (Family D)."""
    from egtalpha.helpers import DELAY, ROLLSUM, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        tr = np.maximum(
            np.maximum(H - L, np.abs(H - DELAY(C, 1))),
            np.abs(L - DELAY(C, 1)),
        )
        pdm = np.where(
            (H > DELAY(H, 1)) & (H - DELAY(H, 1) > DELAY(L, 1) - L),
            H - DELAY(H, 1),
            0.0,
        )
        ndm = np.where(
            (L < DELAY(L, 1)) & (DELAY(L, 1) - L > H - DELAY(H, 1)),
            DELAY(L, 1) - L,
            0.0,
        )
        tr14 = ROLLSUM(tr, 14)
        pdi = ROLLSUM(pdm, 14) / np.maximum(tr14, 1e-8) * 100
        ndi = ROLLSUM(ndm, 14) / np.maximum(tr14, 1e-8) * 100
        dx = np.abs(pdi - ndi) / np.maximum(pdi + ndi, 1e-8) * 100
        adx6 = ROLLMEAN(dx, 6)
        result = (adx6 + DELAY(adx6, 6)) / 2.0
        return result

    return _wrap_factor(df, "gtja_186", _compute, append=append)


# =============================================================================
# Factor #187
# =============================================================================
def add_gtja_187(df, append: bool = True):
    """GTJA Alpha #187 — Rolling Sum of Conditional Max (Family D)."""
    from egtalpha.helpers import DELAY, ROLLSUM
    import numpy as np

    def _compute(sub):
        O = sub["open"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        cond_val = np.where(
            O <= DELAY(O, 1),
            0.0,
            np.maximum(H - O, O - DELAY(O, 1)),
        )
        result = ROLLSUM(cond_val, 20)
        return result

    return _wrap_factor(df, "gtja_187", _compute, append=append)


# =============================================================================
# Factor #188
# =============================================================================
def add_gtja_188(df, append: bool = True):
    """GTJA Alpha #188 — High-Low Range vs SMA Deviation (Family D)."""
    from egtalpha.helpers import SMA_GT
    import numpy as np

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        hl_range = H - L
        sma_range = SMA_GT(hl_range, 11, 2)
        result = ((hl_range - sma_range) / np.maximum(sma_range, 1e-8)) * 100
        return result

    return _wrap_factor(df, "gtja_188", _compute, append=append)


# =============================================================================
# Factor #189
# =============================================================================
def add_gtja_189(df, append: bool = True):
    """GTJA Alpha #189 — Mean Absolute Deviation 6-day (Family E)."""
    from egtalpha.helpers import ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        result = ROLLMEAN(np.abs(C - ROLLMEAN(C, 6)), 6)
        return result

    return _wrap_factor(df, "gtja_189", _compute, append=append)


# =============================================================================
# Factor #190
# =============================================================================
def add_gtja_190(df, append: bool = True):
    """GTJA Alpha #190 — Up/Down Dispersion Ratio (Family B)."""
    from egtalpha.helpers import DELAY, ROLLCOUNT, ROLLSUMIF, LOG
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        r = C / np.maximum(DELAY(C, 1), 1e-8) - 1
        bench = np.power(C / np.maximum(DELAY(C, 19), 1e-8), 1.0 / 20) - 1
        up_count = np.maximum(ROLLCOUNT(r > bench, 20) - 1, 1.0)
        down_count = np.maximum(ROLLCOUNT(r < bench, 20), 1.0)
        up_sum = ROLLSUMIF((r - bench) ** 2, 20, r > bench)
        down_sum = np.maximum(ROLLSUMIF((r - bench) ** 2, 20, r < bench), 1e-8)
        result = LOG(up_count * down_sum / np.maximum(down_count * up_sum, 1e-8))
        return result

    return _wrap_factor(df, "gtja_190", _compute, append=append)


# =============================================================================
# Factor #191
# =============================================================================
def add_gtja_191(df, append: bool = True):
    """GTJA Alpha #191 — Corr Volume Low + Typical Price - Close (Family A)."""
    from egtalpha.helpers import ROLLCORR, ROLLMEAN
    import numpy as np

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (ROLLCORR(ROLLMEAN(V, 20), L, 5) + ((H + L) / 2)) - C
        return result

    return _wrap_factor(df, "gtja_191", _compute, append=append)
