"""eGTAlpha — Guotai Junan 191 Alpha Factors for Python.

Each function takes a long-format panel DataFrame (``date``, ``code``, ``name``,
``open``, ``high``, ``low``, ``close``, ``volume``, ``vwap``, ``amount``, ``return``)
and returns it with a new factor column appended.

The factors are organized into six families:

- Family A: Price-volume correlation factors
- Family B: Price-volume magnitude change factors
- Family C: Time-series ranking factors
- Family D: Long-short power factors
- Family E: Moving average factors
- Family F: Regression residual factors

Usage::

    from egtalpha import add_gtja_001, add_gtja_factors, helpers

    # Single factor
    df = add_gtja_001(df)

    # Batch compute
    df = add_gtja_factors(df, which=[1, 2, 5, 10], verbose=True)

    # Access primitives
    from egtalpha.helpers import RANK, DELAY, CORR, TSRANK, DECAYLINEAR
"""

# ── Factors 1–50 ────────────────────────────────────────────────────────────
from egtalpha.gtja_001_050 import (
    add_gtja_001, add_gtja_002, add_gtja_003, add_gtja_004, add_gtja_005,
    add_gtja_006, add_gtja_007, add_gtja_008, add_gtja_009, add_gtja_010,
    add_gtja_011, add_gtja_012, add_gtja_013, add_gtja_014, add_gtja_015,
    add_gtja_016, add_gtja_017, add_gtja_018, add_gtja_019, add_gtja_020,
    add_gtja_021, add_gtja_022, add_gtja_023, add_gtja_024, add_gtja_025,
    add_gtja_026, add_gtja_027, add_gtja_028, add_gtja_029, add_gtja_030,
    add_gtja_031, add_gtja_032, add_gtja_033, add_gtja_034, add_gtja_035,
    add_gtja_036, add_gtja_037, add_gtja_038, add_gtja_039, add_gtja_040,
    add_gtja_041, add_gtja_042, add_gtja_043, add_gtja_044, add_gtja_045,
    add_gtja_046, add_gtja_047, add_gtja_048, add_gtja_049, add_gtja_050,
)

# ── Factors 51–100 ──────────────────────────────────────────────────────────
from egtalpha.gtja_051_100 import (
    add_gtja_051, add_gtja_052, add_gtja_053, add_gtja_054, add_gtja_055,
    add_gtja_056, add_gtja_057, add_gtja_058, add_gtja_059, add_gtja_060,
    add_gtja_061, add_gtja_062, add_gtja_063, add_gtja_064, add_gtja_065,
    add_gtja_066, add_gtja_067, add_gtja_068, add_gtja_069, add_gtja_070,
    add_gtja_071, add_gtja_072, add_gtja_073, add_gtja_074, add_gtja_075,
    add_gtja_076, add_gtja_077, add_gtja_078, add_gtja_079, add_gtja_080,
    add_gtja_081, add_gtja_082, add_gtja_083, add_gtja_084, add_gtja_085,
    add_gtja_086, add_gtja_087, add_gtja_088, add_gtja_089, add_gtja_090,
    add_gtja_091, add_gtja_092, add_gtja_093, add_gtja_094, add_gtja_095,
    add_gtja_096, add_gtja_097, add_gtja_098, add_gtja_099, add_gtja_100,
)

# ── Factors 131–191 ─────────────────────────────────────────────────────────
from egtalpha.gtja_131_191 import (
    add_gtja_131, add_gtja_132, add_gtja_133, add_gtja_134, add_gtja_135,
    add_gtja_136, add_gtja_137, add_gtja_138, add_gtja_139, add_gtja_140,
    add_gtja_141, add_gtja_142, add_gtja_143, add_gtja_144, add_gtja_145,
    add_gtja_146, add_gtja_147, add_gtja_148, add_gtja_149, add_gtja_150,
    add_gtja_151, add_gtja_152, add_gtja_153, add_gtja_154, add_gtja_155,
    add_gtja_156, add_gtja_157, add_gtja_158, add_gtja_159, add_gtja_160,
    add_gtja_161, add_gtja_162, add_gtja_163, add_gtja_164, add_gtja_165,
    add_gtja_166, add_gtja_167, add_gtja_168, add_gtja_169, add_gtja_170,
    add_gtja_171, add_gtja_172, add_gtja_173, add_gtja_174, add_gtja_175,
    add_gtja_176, add_gtja_177, add_gtja_178, add_gtja_179, add_gtja_180,
    add_gtja_181, add_gtja_182, add_gtja_183, add_gtja_184, add_gtja_185,
    add_gtja_186, add_gtja_187, add_gtja_188, add_gtja_189, add_gtja_190,
    add_gtja_191,
)

# ── Utilities ───────────────────────────────────────────────────────────────
from egtalpha.utils import add_gtja_factors, get_gtja_factors

__all__ = [
    # Factors 1-50
    "add_gtja_001", "add_gtja_002", "add_gtja_003", "add_gtja_004", "add_gtja_005",
    "add_gtja_006", "add_gtja_007", "add_gtja_008", "add_gtja_009", "add_gtja_010",
    "add_gtja_011", "add_gtja_012", "add_gtja_013", "add_gtja_014", "add_gtja_015",
    "add_gtja_016", "add_gtja_017", "add_gtja_018", "add_gtja_019", "add_gtja_020",
    "add_gtja_021", "add_gtja_022", "add_gtja_023", "add_gtja_024", "add_gtja_025",
    "add_gtja_026", "add_gtja_027", "add_gtja_028", "add_gtja_029", "add_gtja_030",
    "add_gtja_031", "add_gtja_032", "add_gtja_033", "add_gtja_034", "add_gtja_035",
    "add_gtja_036", "add_gtja_037", "add_gtja_038", "add_gtja_039", "add_gtja_040",
    "add_gtja_041", "add_gtja_042", "add_gtja_043", "add_gtja_044", "add_gtja_045",
    "add_gtja_046", "add_gtja_047", "add_gtja_048", "add_gtja_049", "add_gtja_050",
    # Factors 51-100
    "add_gtja_051", "add_gtja_052", "add_gtja_053", "add_gtja_054", "add_gtja_055",
    "add_gtja_056", "add_gtja_057", "add_gtja_058", "add_gtja_059", "add_gtja_060",
    "add_gtja_061", "add_gtja_062", "add_gtja_063", "add_gtja_064", "add_gtja_065",
    "add_gtja_066", "add_gtja_067", "add_gtja_068", "add_gtja_069", "add_gtja_070",
    "add_gtja_071", "add_gtja_072", "add_gtja_073", "add_gtja_074", "add_gtja_075",
    "add_gtja_076", "add_gtja_077", "add_gtja_078", "add_gtja_079", "add_gtja_080",
    "add_gtja_081", "add_gtja_082", "add_gtja_083", "add_gtja_084", "add_gtja_085",
    "add_gtja_086", "add_gtja_087", "add_gtja_088", "add_gtja_089", "add_gtja_090",
    "add_gtja_091", "add_gtja_092", "add_gtja_093", "add_gtja_094", "add_gtja_095",
    "add_gtja_096", "add_gtja_097", "add_gtja_098", "add_gtja_099", "add_gtja_100",
    # Factors 131-191
    "add_gtja_131", "add_gtja_132", "add_gtja_133", "add_gtja_134", "add_gtja_135",
    "add_gtja_136", "add_gtja_137", "add_gtja_138", "add_gtja_139", "add_gtja_140",
    "add_gtja_141", "add_gtja_142", "add_gtja_143", "add_gtja_144", "add_gtja_145",
    "add_gtja_146", "add_gtja_147", "add_gtja_148", "add_gtja_149", "add_gtja_150",
    "add_gtja_151", "add_gtja_152", "add_gtja_153", "add_gtja_154", "add_gtja_155",
    "add_gtja_156", "add_gtja_157", "add_gtja_158", "add_gtja_159", "add_gtja_160",
    "add_gtja_161", "add_gtja_162", "add_gtja_163", "add_gtja_164", "add_gtja_165",
    "add_gtja_166", "add_gtja_167", "add_gtja_168", "add_gtja_169", "add_gtja_170",
    "add_gtja_171", "add_gtja_172", "add_gtja_173", "add_gtja_174", "add_gtja_175",
    "add_gtja_176", "add_gtja_177", "add_gtja_178", "add_gtja_179", "add_gtja_180",
    "add_gtja_181", "add_gtja_182", "add_gtja_183", "add_gtja_184", "add_gtja_185",
    "add_gtja_186", "add_gtja_187", "add_gtja_188", "add_gtja_189", "add_gtja_190",
    "add_gtja_191",
    # Utilities
    "add_gtja_factors",
    "get_gtja_factors",
]

__version__ = "0.1.0"
