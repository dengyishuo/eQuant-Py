"""GTJA Alpha Factors #001 - #050.

Each function implements a single Guotai Junan alpha factor following the
standard formula pattern.  Import the helpers you need *inside* the function
body — there is no file-level import block.
"""


def add_gtja_001(df, append: bool = True):
    """GTJA Alpha #001 — Turnover / reversal correlation (Family A)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * ROLLCORR(
            RANK(DELTA(np.log(V), 1)),
            RANK((C - O) / O),
            6,
        )
        return result

    return _wrap_factor(df, "gtja_001", _compute, append=append)


def add_gtja_002(df, append: bool = True):
    """GTJA Alpha #002 — Intraday reversal (Family D)."""
    import numpy as np
    from egtalpha.helpers import DELTA
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        denom = np.maximum(H - L, 1e-8)
        raw = ((C - L) - (H - C)) / denom
        result = -1 * DELTA(raw, 1)
        return result

    return _wrap_factor(df, "gtja_002", _compute, append=append)


def add_gtja_003(df, append: bool = True):
    """GTJA Alpha #003 — Signed volume with threshold (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELAY, ROLLSUM
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        cd1 = DELAY(C, 1)
        threshold = np.where(
            C > cd1,
            np.minimum(L, cd1),
            np.maximum(H, cd1),
        )
        signed = np.where(C == cd1, 0.0, C - threshold)
        result = ROLLSUM(signed, 6)
        return result

    return _wrap_factor(df, "gtja_003", _compute, append=append)


def add_gtja_004(df, append: bool = True):
    """GTJA Alpha #004 — Bollinger-like breakout (Family E)."""
    import numpy as np
    from egtalpha.helpers import ROLLMEAN, ROLLSTD, ROLLSUM
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        ma8 = ROLLSUM(C, 8) / 8.0
        std8 = ROLLSTD(C, 8)
        ma2 = ROLLSUM(C, 2) / 2.0
        mv20 = ROLLMEAN(V, 20)
        result = np.where(
            (ma8 + std8) < ma2,
            -1.0,
            np.where(ma2 < (ma8 - std8), 1.0, np.where(V / mv20 >= 1.0, 1.0, -1.0)),
        )
        return result

    return _wrap_factor(df, "gtja_004", _compute, append=append)


def add_gtja_005(df, append: bool = True):
    """GTJA Alpha #005 — Volume-price rank corr extremum (Family C)."""
    import numpy as np
    from egtalpha.helpers import TSMAX, TSRANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * TSMAX(
            ROLLCORR(TSRANK(V, 5), TSRANK(H, 5), 5),
            3,
        )
        return result

    return _wrap_factor(df, "gtja_005", _compute, append=append)


def add_gtja_006(df, append: bool = True):
    """GTJA Alpha #006 — Open-volume rank corr (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * ROLLCORR(RANK(O), RANK(V), 10)
        return result

    return _wrap_factor(df, "gtja_006", _compute, append=append)


def add_gtja_007(df, append: bool = True):
    """GTJA Alpha #007 — Price range / momentum rank (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        cd1 = DELAY(C, 1)
        a = np.maximum(H - C, C - cd1)
        b = np.minimum(C - L, C - cd1)
        result = (RANK(a) + RANK(b)) * -1
        return result

    return _wrap_factor(df, "gtja_007", _compute, append=append)


def add_gtja_008(df, append: bool = True):
    """GTJA Alpha #008 — Turnover / reversal corr (5) (Family A)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * ROLLCORR(
            RANK(DELTA(np.log(V), 1)),
            RANK((C - O) / O),
            5,
        )
        return result

    return _wrap_factor(df, "gtja_008", _compute, append=append)


def add_gtja_009(df, append: bool = True):
    """GTJA Alpha #009 — Intraday reversal delta + volume rank (Family D)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        denom = np.maximum(H - L, 1e-8)
        raw = ((C - L) - (H - C)) / denom
        result = RANK(DELTA(raw, 1)) * -1 + RANK(DELTA(V, 1))
        return result

    return _wrap_factor(df, "gtja_009", _compute, append=append)


def add_gtja_010(df, append: bool = True):
    """GTJA Alpha #010 — Lagged close-volume rank corr (Family A)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * ROLLCORR(RANK(DELAY(C, 1)), RANK(V), 5)
        return result

    return _wrap_factor(df, "gtja_010", _compute, append=append)


def add_gtja_011(df, append: bool = True):
    """GTJA Alpha #011 — Range-volume rank corr (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * ROLLCORR(RANK(H - L), RANK(V), 10)
        return result

    return _wrap_factor(df, "gtja_011", _compute, append=append)


def add_gtja_012(df, append: bool = True):
    """GTJA Alpha #012 — Volume-contrarian signal (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELTA, SIGN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = SIGN(DELTA(V, 1)) * (-1 * DELTA(C, 1))
        return result

    return _wrap_factor(df, "gtja_012", _compute, append=append)


def add_gtja_013(df, append: bool = True):
    """GTJA Alpha #013 — Close-volume rank covariance (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLCOV
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * RANK(ROLLCOV(RANK(C), RANK(V), 5))
        return result

    return _wrap_factor(df, "gtja_013", _compute, append=append)


def add_gtja_014(df, append: bool = True):
    """GTJA Alpha #014 — Return reversal × open-volume corr (Family A)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        R = sub["return"].values.astype("float64")
        result = (
            -1 * RANK(DELTA(R, 1)) * ROLLCORR(RANK(O), RANK(V), 10)
        )
        return result

    return _wrap_factor(df, "gtja_014", _compute, append=append)


def add_gtja_015(df, append: bool = True):
    """GTJA Alpha #015 — High-volume corr rank sum (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLCORR, ROLLSUM
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        rank_corr = RANK(ROLLCORR(RANK(H), RANK(V), 3))
        result = -1 * ROLLSUM(rank_corr, 3)
        return result

    return _wrap_factor(df, "gtja_015", _compute, append=append)


def add_gtja_016(df, append: bool = True):
    """GTJA Alpha #016 — Return vol × close-volume corr (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLSTD, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        R = sub["return"].values.astype("float64")
        result = (
            -1 * RANK(ROLLSTD(R, 5)) * ROLLCORR(RANK(C), RANK(V), 5)
        )
        return result

    return _wrap_factor(df, "gtja_016", _compute, append=append)


def add_gtja_017(df, append: bool = True):
    """GTJA Alpha #017 — Mean-volume/close corr rank (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLCORR, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(ROLLCORR(ROLLMEAN(V, 20), ROLLMEAN(C, 20), 5)) * -1
        return result

    return _wrap_factor(df, "gtja_017", _compute, append=append)


def add_gtja_018(df, append: bool = True):
    """GTJA Alpha #018 — Open-gap vol + corr (Family B)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLSTD, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            -1 * RANK(ROLLSTD(C - O, 5)) + ROLLCORR(RANK(C), RANK(V), 5)
        )
        return result

    return _wrap_factor(df, "gtja_018", _compute, append=append)


def add_gtja_019(df, append: bool = True):
    """GTJA Alpha #019 — Price/volume reversal rank (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            -1 * RANK(DELAY(C, 1) - C) + RANK(DELAY(V, 1) - V)
        )
        return result

    return _wrap_factor(df, "gtja_019", _compute, append=append)


def add_gtja_020(df, append: bool = True):
    """GTJA Alpha #020 — Delta diff × corr (Family A)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            -1
            * RANK(DELTA(C, 1) - DELTA(V, 1))
            * ROLLCORR(RANK(C), RANK(V), 5)
        )
        return result

    return _wrap_factor(df, "gtja_020", _compute, append=append)


def add_gtja_021(df, append: bool = True):
    """GTJA Alpha #021 — Price-volume delta rank product (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(DELTA(C, 1)) * RANK(DELTA(V, 1)) * -1
        return result

    return _wrap_factor(df, "gtja_021", _compute, append=append)


def add_gtja_022(df, append: bool = True):
    """GTJA Alpha #022 — Low-volume corr + high-close delta (Family D)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            -1 * RANK(ROLLCORR(RANK(L), RANK(V), 10))
            + RANK(DELTA(H, 1) - DELTA(C, 1))
        )
        return result

    return _wrap_factor(df, "gtja_022", _compute, append=append)


def add_gtja_023(df, append: bool = True):
    """GTJA Alpha #023 — High break count ranks (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        h1 = DELAY(H, 1)
        h2 = DELAY(H, 2)
        h3 = DELAY(H, 3)
        h4 = DELAY(H, 4)
        r1 = RANK(np.where(h1 > h2, 1.0, 0.0))
        r2 = RANK(np.where(h1 > h3, 1.0, 0.0))
        r3 = RANK(np.where(h1 > h4, 1.0, 0.0))
        result = r1 + r2 + r3
        return result

    return _wrap_factor(df, "gtja_023", _compute, append=append)


def add_gtja_024(df, append: bool = True):
    """GTJA Alpha #024 — Low break count ranks (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        L = sub["low"].values.astype("float64")
        l1 = DELAY(L, 1)
        l2 = DELAY(L, 2)
        l3 = DELAY(L, 3)
        l4 = DELAY(L, 4)
        r1 = RANK(np.where(l1 < l2, 1.0, 0.0))
        r2 = RANK(np.where(l1 < l3, 1.0, 0.0))
        r3 = RANK(np.where(l1 < l4, 1.0, 0.0))
        result = r1 + r2 + r3
        return result

    return _wrap_factor(df, "gtja_024", _compute, append=append)


def add_gtja_025(df, append: bool = True):
    """GTJA Alpha #025 — Decay linear of close-volume corr rank (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, DECAYLINEAR, ROLLCORR, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        corr = ROLLCORR(RANK(C), RANK(ROLLMEAN(V, 5)), 10)
        result = RANK(DECAYLINEAR(corr, 5)) * -1
        return result

    return _wrap_factor(df, "gtja_025", _compute, append=append)


def add_gtja_026(df, append: bool = True):
    """GTJA Alpha #026 — Volume-rank / gap corr (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * RANK(ROLLCORR(RANK(V), RANK(C - O), 10))
        return result

    return _wrap_factor(df, "gtja_026", _compute, append=append)


def add_gtja_027(df, append: bool = True):
    """GTJA Alpha #027 — Close-VWAP spread + vol rank (Family B)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLSUM, ROLLSTD
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        W = sub["vwap"].values.astype("float64")
        result = (
            -1 * RANK(ROLLSUM((C - W) / (W + 1e-8), 5))
            + RANK(ROLLSTD(C, 5))
        )
        return result

    return _wrap_factor(df, "gtja_027", _compute, append=append)


def add_gtja_028(df, append: bool = True):
    """GTJA Alpha #028 — Volume ratio + gap rank (Family B)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            -1 * RANK(V / ROLLMEAN(V, 20)) + RANK(C - O)
        )
        return result

    return _wrap_factor(df, "gtja_028", _compute, append=append)


def add_gtja_029(df, append: bool = True):
    """GTJA Alpha #029 — Lagged-mean / high deviation ranks (Family E)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        result = (
            RANK(DELAY(C, 1) - ROLLMEAN(C, 5))
            + RANK(C - H)
            + RANK(H - ROLLMEAN(H, 5))
        )
        return result

    return _wrap_factor(df, "gtja_029", _compute, append=append)


def add_gtja_030(df, append: bool = True):
    """GTJA Alpha #030 — Low-mean / gap deviation ranks (Family E)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = (
            RANK(DELAY(L, 1) - ROLLMEAN(L, 5))
            + RANK(L - ROLLMEAN(L, 5))
            + RANK(C - O)
        )
        return result

    return _wrap_factor(df, "gtja_030", _compute, append=append)


def add_gtja_031(df, append: bool = True):
    """GTJA Alpha #031 — Triple price-component rank (Family D)."""
    import numpy as np
    from egtalpha.helpers import RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = RANK(C - O) + RANK(O - L) + RANK(H - C)
        return result

    return _wrap_factor(df, "gtja_031", _compute, append=append)


def add_gtja_032(df, append: bool = True):
    """GTJA Alpha #032 — Gap + volume ratio rank (Family D)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            -1 * RANK(DELAY(C, 1) - O) + RANK(V / ROLLMEAN(V, 20))
        )
        return result

    return _wrap_factor(df, "gtja_032", _compute, append=append)


def add_gtja_033(df, append: bool = True):
    """GTJA Alpha #033 — Lagged-close × volume ratio (Family E)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            RANK(DELAY(C, 1) - ROLLMEAN(C, 5))
            * RANK(V / ROLLMEAN(V, 5))
            * -1
        )
        return result

    return _wrap_factor(df, "gtja_033", _compute, append=append)


def add_gtja_034(df, append: bool = True):
    """GTJA Alpha #034 — Triple price-mean rank (Family E)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = (
            RANK(L - ROLLMEAN(L, 5))
            + RANK(H - ROLLMEAN(H, 5))
            + RANK(C - ROLLMEAN(C, 5))
        )
        return result

    return _wrap_factor(df, "gtja_034", _compute, append=append)


def add_gtja_035(df, append: bool = True):
    """GTJA Alpha #035 — Gap + volume composite rank (Family D)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            RANK(DELAY(C, 1) - O)
            + RANK(C - O)
            + RANK(V / ROLLMEAN(V, 20))
        )
        return result

    return _wrap_factor(df, "gtja_035", _compute, append=append)


def add_gtja_036(df, append: bool = True):
    """GTJA Alpha #036 — Open-mean deviation ranks (Family E)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        O = sub["open"].values.astype("float64")
        result = (
            RANK(O - ROLLMEAN(O, 5)) * -1
            + RANK(O - ROLLMEAN(O, 10))
        )
        return result

    return _wrap_factor(df, "gtja_036", _compute, append=append)


def add_gtja_037(df, append: bool = True):
    """GTJA Alpha #037 — Lagged gap-volume corr rank (Family A)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = RANK(
            ROLLCORR(
                RANK(DELAY(O - C, 1)),
                RANK(DELAY(V, 1)),
                6,
            )
        ) * -1
        return result

    return _wrap_factor(df, "gtja_037", _compute, append=append)


def add_gtja_038(df, append: bool = True):
    """GTJA Alpha #038 — Close tsrank × volume vol (Family C)."""
    import numpy as np
    from egtalpha.helpers import RANK, TSRANK, ROLLSTD
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            (-1 * RANK(TSRANK(C, 10)))
            * RANK(ROLLSTD(V, 10) / (V + 1e-8))
        )
        return result

    return _wrap_factor(df, "gtja_038", _compute, append=append)


def add_gtja_039(df, append: bool = True):
    """GTJA Alpha #039 — Close momentum × volume vol (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK, ROLLSTD
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            -1
            * RANK(DELTA(C, 7))
            * (1.0 - RANK(ROLLSTD(V, 20) / (V + 1e-8)))
        )
        return result

    return _wrap_factor(df, "gtja_039", _compute, append=append)


def add_gtja_040(df, append: bool = True):
    """GTJA Alpha #040 — Decay of high-open × volume ratio (Family B)."""
    import numpy as np
    from egtalpha.helpers import RANK, DECAYLINEAR, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            RANK(DECAYLINEAR(H - O, 5))
            * RANK(V / ROLLMEAN(V, 5))
        )
        return result

    return _wrap_factor(df, "gtja_040", _compute, append=append)


def add_gtja_041(df, append: bool = True):
    """GTJA Alpha #041 — High-volume corr + vol rank (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLCORR, ROLLSTD
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            -1 * ROLLCORR(RANK(H), RANK(V), 5)
            + RANK(ROLLSTD(C, 5))
        )
        return result

    return _wrap_factor(df, "gtja_041", _compute, append=append)


def add_gtja_042(df, append: bool = True):
    """GTJA Alpha #042 — High volatility × corr rank (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLSTD, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            (-1 * RANK(ROLLSTD(H, 10)))
            * ROLLCORR(RANK(H), RANK(V), 10)
        )
        return result

    return _wrap_factor(df, "gtja_042", _compute, append=append)


def add_gtja_043(df, append: bool = True):
    """GTJA Alpha #043 — Low-volume corr rank sum (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLCORR, ROLLSUM
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        L = sub["low"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        rank_corr = RANK(ROLLCORR(RANK(L), RANK(V), 5))
        result = ROLLSUM(rank_corr, 3) * -1
        return result

    return _wrap_factor(df, "gtja_043", _compute, append=append)


def add_gtja_044(df, append: bool = True):
    """GTJA Alpha #044 — High × mean-volume corr (Family A)."""
    import numpy as np
    from egtalpha.helpers import RANK, ROLLMEAN, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = -1 * ROLLCORR(
            RANK(H), RANK(ROLLMEAN(V, 5)), 5
        )
        return result

    return _wrap_factor(df, "gtja_044", _compute, append=append)


def add_gtja_045(df, append: bool = True):
    """GTJA Alpha #045 — Close sum delta + open-volume corr (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK, ROLLSUM, ROLLCORR
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        O = sub["open"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            -1 * RANK(DELTA(ROLLSUM(C, 5), 5))
            + ROLLCORR(RANK(O), RANK(V), 5)
        )
        return result

    return _wrap_factor(df, "gtja_045", _compute, append=append)


def add_gtja_046(df, append: bool = True):
    """GTJA Alpha #046 — Price/volume long-run reversal (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            RANK(DELAY(C, 1) - DELAY(C, 11))
            + RANK(DELAY(V, 1) - DELAY(V, 11))
        ) * -1
        return result

    return _wrap_factor(df, "gtja_046", _compute, append=append)


def add_gtja_047(df, append: bool = True):
    """GTJA Alpha #047 — Price momentum ratio × volume delta (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        denom = RANK(V / ROLLMEAN(V, 20)) + 1e-8
        result = (
            (-1 * RANK(DELTA(C, 1)) / denom)
            * DELTA(V, 1)
        )
        return result

    return _wrap_factor(df, "gtja_047", _compute, append=append)


def add_gtja_048(df, append: bool = True):
    """GTJA Alpha #048 — Price level change ranks (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = (
            RANK(DELAY(L, 1))
            - RANK(DELAY(L, 3))
            + RANK(DELAY(C, 1))
            - RANK(DELAY(C, 3))
        )
        return result

    return _wrap_factor(df, "gtja_048", _compute, append=append)


def add_gtja_049(df, append: bool = True):
    """GTJA Alpha #049 — High vol + volume ratio + momentum rank (Family B)."""
    import numpy as np
    from egtalpha.helpers import DELAY, RANK, ROLLSTD, ROLLMEAN
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        V = sub["volume"].values.astype("float64")
        result = (
            RANK(ROLLSTD(H, 5))
            + RANK(V / ROLLMEAN(V, 5))
            + RANK(C - DELAY(C, 1))
        )
        return result

    return _wrap_factor(df, "gtja_049", _compute, append=append)


def add_gtja_050(df, append: bool = True):
    """GTJA Alpha #050 — Intraday reversal delta rank (Family D)."""
    import numpy as np
    from egtalpha.helpers import DELTA, RANK
    from egtalpha._panel import _wrap_factor

    def _compute(sub):
        C = sub["close"].values.astype("float64")
        H = sub["high"].values.astype("float64")
        L = sub["low"].values.astype("float64")
        result = RANK(DELTA((C - L) - (H - C), 1)) * -1
        return result

    return _wrap_factor(df, "gtja_050", _compute, append=append)
