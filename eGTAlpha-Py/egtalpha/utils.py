"""Batch wrapper and utility functions for eGTAlpha."""

from __future__ import annotations

import importlib
from typing import List, Optional

import pandas as pd


# Registry of all available factor numbers
AVAILABLE_FACTORS = list(range(1, 101)) + list(range(131, 192))


def add_gtja_factors(
    df: pd.DataFrame,
    which: Optional[List[int]] = None,
    append: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """Batch-compute multiple GTJA alpha factors.

    Parameters
    ----------
    df : DataFrame
        Long-format panel with columns: date, code, name, open, high, low,
        close, volume, vwap, amount, return.
    which : list of int, optional
        Which factors to compute. Defaults to all available (1-100, 131-191).
    append : bool
        If True, append new columns to *df*. If False, return only key cols +
        factor columns.
    verbose : bool
        If True, print progress for each factor.

    Returns
    -------
    DataFrame
    """
    if which is None:
        which = AVAILABLE_FACTORS

    # Validate
    invalid = [n for n in which if n not in AVAILABLE_FACTORS]
    if invalid:
        import warnings
        warnings.warn(
            f"Factors {invalid} are not available. "
            f"Factors 101-130 are missing from the source document. Skipping them."
        )

    valid = sorted(set(which) & set(AVAILABLE_FACTORS))
    if not valid:
        raise ValueError(
            f"No valid factor numbers. Available: 1-100, 131-191."
        )

    result = df.copy()

    for num in valid:
        col_name = f"gtja_{num:03d}"
        func_name = f"add_gtja_{num:03d}"

        if verbose:
            print(f"Computing GTJA Alpha #{num} ({col_name}) ...")

        # Determine which module contains this factor
        if 1 <= num <= 50:
            mod_name = "egtalpha.gtja_001_050"
        elif 51 <= num <= 100:
            mod_name = "egtalpha.gtja_051_100"
        else:
            mod_name = "egtalpha.gtja_131_191"

        mod = importlib.import_module(mod_name)
        func = getattr(mod, func_name)

        # Call the factor function
        fres = func(df, append=False)

        # Extract just the factor column and join by date + code
        factor_df = fres[["date", "code", col_name]]
        result = result.merge(factor_df, on=["date", "code"], how="left")

        if verbose:
            print(f"  -> done.")

    if not append:
        keep = [c for c in ["date", "code", "name"] if c in result.columns]
        keep += [f"gtja_{n:03d}" for n in valid]
        return result[keep]

    return result


def get_gtja_factors() -> List[int]:
    """Return the list of all available factor numbers.

    Note: factors #101-130 are missing from the source document.
    """
    return AVAILABLE_FACTORS[:]


__all__ = ["add_gtja_factors", "get_gtja_factors"]
