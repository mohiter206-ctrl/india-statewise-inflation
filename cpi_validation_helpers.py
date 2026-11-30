"""
CPI validation and safe short-gap imputation helpers for India CPI Research Intelligence.

Expected panel format:
    Date, Sector, <one column per State/UT>

This module is intentionally separate from app.py so it can be integrated without
changing the website's layout or existing forecasting workflows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EXPECTED_SECTORS = ("Rural", "Urban", "Rural+Urban")


def validate_cpi_panel(
    panel: pd.DataFrame,
    expected_states: int = 28,
    expected_sectors: tuple[str, ...] = EXPECTED_SECTORS,
    start: str = "2011-01-01",
    end: str = "2023-05-01",
) -> tuple[pd.DataFrame, dict]:
    """Return a detailed validation table and summary; never alters the input."""
    required = {"Date", "Sector"}
    missing_columns = sorted(required - set(panel.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = panel.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    df["Sector"] = df["Sector"].astype("string").str.strip()
    state_cols = [c for c in df.columns if c not in ("Date", "Sector")]

    issues: list[dict] = []

    def add(check, status, count, detail):
        issues.append({"Check": check, "Status": status, "Count": int(count), "Details": detail})

    bad_dates = int(df["Date"].isna().sum())
    add("Valid month values", "PASS" if bad_dates == 0 else "FAIL", bad_dates,
        "Rows with unparseable dates." if bad_dates else "All dates parsed.")

    duplicate_mask = df.duplicated(["Date", "Sector"], keep=False) & df["Date"].notna()
    duplicate_groups = int(df.loc[duplicate_mask, ["Date", "Sector"]].drop_duplicates().shape[0])
    add("Duplicate sector-month keys", "PASS" if duplicate_groups == 0 else "FAIL",
        duplicate_groups, "Duplicate Date × Sector groups; resolve explicitly, do not silently aggregate.")

    add("State/UT column count", "PASS" if len(state_cols) == expected_states else "CHECK",
        len(state_cols), f"Expected {expected_states} state/UT columns.")

    observed_sectors = set(df["Sector"].dropna().astype(str))
    missing_sectors = sorted(set(expected_sectors) - observed_sectors)
    unexpected_sectors = sorted(observed_sectors - set(expected_sectors))
    sector_issue_count = len(missing_sectors) + len(unexpected_sectors)
    add("Sector coverage", "PASS" if sector_issue_count == 0 else "FAIL",
        sector_issue_count,
        f"Missing sectors: {missing_sectors or 'none'}; unexpected sectors: {unexpected_sectors or 'none'}.")

    start_ts = pd.Timestamp(start).to_period("M").to_timestamp()
    end_ts = pd.Timestamp(end).to_period("M").to_timestamp()
    expected_months = pd.date_range(start_ts, end_ts, freq="MS")
    out_of_range = int((df["Date"].notna() & ~df["Date"].between(start_ts, end_ts)).sum())
    add("Date range", "PASS" if out_of_range == 0 else "CHECK", out_of_range,
        f"Expected {start_ts:%b %Y} through {end_ts:%b %Y}.")

    expected_keys = pd.MultiIndex.from_product(
        [expected_sectors, expected_months], names=["Sector", "Date"]
    )
    actual_keys = pd.MultiIndex.from_frame(
        df.loc[df["Date"].notna() & df["Sector"].notna(), ["Sector", "Date"]].drop_duplicates()
    )
    missing_keys = expected_keys.difference(actual_keys)
    extra_keys = actual_keys.difference(expected_keys)
    add("Missing sector-month rows", "PASS" if len(missing_keys) == 0 else "FAIL",
        len(missing_keys), "Absent Sector × Month rows in the expected calendar.")
    add("Unexpected sector-month rows", "PASS" if len(extra_keys) == 0 else "CHECK",
        len(extra_keys), "Rows outside the expected sector/calendar grid.")

    numeric = df[state_cols].apply(pd.to_numeric, errors="coerce")
    nonnumeric = int(sum(
        df[c].notna().sum() - numeric[c].notna().sum() for c in state_cols
    ))
    add("Non-numeric CPI cells", "PASS" if nonnumeric == 0 else "FAIL", nonnumeric,
        "Nonblank values that cannot be converted to numbers.")

    missing_cells = int(numeric.isna().sum().sum())
    add("Missing CPI cells", "PASS" if missing_cells == 0 else "CHECK", missing_cells,
        "Blank State/UT × Sector × Month values; inspect before any imputation.")

    nonpositive = int((numeric.notna() & (numeric <= 0)).sum().sum())
    add("Non-positive CPI cells", "PASS" if nonpositive == 0 else "FAIL", nonpositive,
        "CPI index values must be positive.")

    finite = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
    nonfinite = int((numeric.notna().to_numpy() & ~finite).sum())
    add("Infinite CPI cells", "PASS" if nonfinite == 0 else "FAIL", nonfinite,
        "CPI values must be finite.")

    summary = {
        "rows": len(df),
        "state_count": len(state_cols),
        "states": state_cols,
        "observed_sectors": sorted(observed_sectors),
        "expected_month_count": len(expected_months),
        "expected_start": start_ts,
        "expected_end": end_ts,
        "missing_cpi_cells": missing_cells,
        "duplicate_sector_month_groups": duplicate_groups,
        "missing_sector_month_rows": len(missing_keys),
        "non_numeric_cpi_cells": nonnumeric,
        "non_positive_cpi_cells": nonpositive,
        "non_finite_cpi_cells": nonfinite,
        "all_checks_pass": all(x["Status"] == "PASS" for x in issues),
    }
    return pd.DataFrame(issues), summary


def interpolate_only_short_internal_gaps(
    series: pd.Series, max_gap: int = 2
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Fill only complete internal NaN runs of length <= max_gap.
    Does not fill leading/trailing gaps or partially fill longer runs.
    """
    if max_gap < 1:
        raise ValueError("max_gap must be at least 1")

    original = pd.to_numeric(series, errors="coerce").copy()
    result = original.copy()
    missing = original.isna()
    groups = (missing.ne(missing.shift(fill_value=False))).cumsum()
    audit = []

    for _, idx in original[missing].groupby(groups[missing]).groups.items():
        idx = list(idx)
        run_length = len(idx)
        left_pos = original.index.get_loc(idx[0]) - 1
        right_pos = original.index.get_loc(idx[-1]) + 1

        internal = left_pos >= 0 and right_pos < len(original)
        if run_length <= max_gap and internal:
            # Interpolate only across this eligible gap.
            candidate = original.interpolate(method="linear", limit_area="inside")
            for key in idx:
                result.loc[key] = candidate.loc[key]
            action = "Interpolated"
        else:
            action = "Left missing"

        audit.append({
            "Index_start": idx[0],
            "Index_end": idx[-1],
            "Gap_length": run_length,
            "Action": action,
            "Reason": (
                "Internal gap within configured limit" if action == "Interpolated"
                else "Leading/trailing gap or gap exceeds configured limit"
            ),
        })

    return result, pd.DataFrame(audit)
