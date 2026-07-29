"""Shared panel-data utilities for the egtalpha factor module."""

from __future__ import annotations

from typing import Optional, Sequence

import pandas as pd

from equant.utils.panel import slim_output, sort_panel, validate_panel


def _resolve_col(df: pd.DataFrame, default: str, col: Optional[str] = None) -> str:
    """Resolve a column name with case-insensitive fallback."""
    if col is not None and col in df.columns:
        return col
    if col is not None:
        for c in df.columns:
            if c.lower() == col.lower():
                return c
    if default in df.columns:
        return default
    for c in df.columns:
        if c.lower() == default.lower():
            return c
    raise KeyError(f"Column '{col or default}' not found in DataFrame")


def _wrap_factor(
    df: pd.DataFrame,
    col: str,
    formula,
    append: bool = True,
) -> pd.DataFrame:
    """Generic wrapper that groups by code, sorts by date, applies formula, returns slim_output.

    Parameters
    ----------
    df : DataFrame
        Long-format panel.
    col : str
        Output column name (e.g. ``"gtja_001"``).
    formula : callable
        A function ``f(sub_df) -> pd.Series`` that computes the factor for a single asset's time-series.
    append : bool
    """
    validate_panel(df)
    result = df.copy()
    result[col] = pd.NA

    for code, idx in result.groupby("code", sort=False).groups.items():
        sub = result.loc[idx].sort_values("date")
        # Ensure we have numpy float arrays for performance
        result.loc[sub.index, col] = formula(sub).values

    return slim_output(result, col, append)


__all__ = ["_resolve_col", "_wrap_factor"]
