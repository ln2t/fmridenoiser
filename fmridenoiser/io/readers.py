"""File readers for various formats."""

import fnmatch
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any
import json


def expand_confound_wildcards(
    confound_patterns: List[str],
    available_columns: List[str],
) -> List[str]:
    """Expand wildcard patterns to match actual confound column names."""
    expanded = []
    seen = set()
    
    for pattern in confound_patterns:
        if '*' in pattern or '?' in pattern or '[' in pattern:
            matches = sorted(fnmatch.filter(available_columns, pattern))
            for match in matches:
                if match not in seen:
                    expanded.append(match)
                    seen.add(match)
        else:
            if pattern not in seen:
                expanded.append(pattern)
                seen.add(pattern)
    
    return expanded


def load_confounds(
    confounds_path: Path,
    confound_names: List[str],
    sample_mask: np.ndarray = None,
    impute: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """Load and extract confounds from TSV file.
    
    Supports wildcard patterns in confound names.
    
    Args:
        confounds_path: Path to fMRIPrep confounds TSV file
        confound_names: List of confound column names or wildcard patterns
    
    Returns:
        Tuple of (confounds_array, expanded_names)
    """
    if not confounds_path.exists():
        raise FileNotFoundError(f"Confounds file not found: {confounds_path}")
    
    df = pd.read_csv(confounds_path, sep='\t')
    expanded_names = expand_confound_wildcards(confound_names, df.columns.tolist())
    
    # Check patterns had matches
    for pattern in confound_names:
        if '*' in pattern or '?' in pattern or '[' in pattern:
            matches = fnmatch.filter(df.columns.tolist(), pattern)
            if not matches:
                available = sorted(df.columns.tolist())
                raise ValueError(
                    f"No confounds matching pattern '{pattern}' in {confounds_path.name}.\n"
                    f"  Available columns: {available[:15]}{'...' if len(available) > 15 else ''}"
                )
        else:
            if pattern not in df.columns:
                available = sorted(df.columns.tolist())
                similar = [c for c in available if pattern.lower() in c.lower()]
                suggestion = f"\n  Similar columns: {similar[:5]}" if similar else ""
                raise ValueError(
                    f"Confound '{pattern}' not found in {confounds_path.name}.{suggestion}\n"
                    f"  Available columns: {available[:15]}{'...' if len(available) > 15 else ''}"
                )
    
    if not expanded_names:
        raise ValueError(f"No confounds selected after expanding patterns: {confound_names}")
    
    confounds = df[expanded_names].to_numpy(dtype=float, copy=True)
    if impute:
        keep = np.ones(confounds.shape[0], dtype=bool) if sample_mask is None else np.asarray(sample_mask)
        confounds, _ = impute_retained_confounds(confounds, keep)

    return confounds, expanded_names


def load_json_sidecar(json_path: Path) -> Dict[str, Any]:
    """Load JSON sidecar file."""
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    with json_path.open() as f:
        return json.load(f)


def get_repetition_time(json_path: Path) -> float:
    """Get repetition time (TR) from JSON sidecar."""
    data = load_json_sidecar(json_path)
    if 'RepetitionTime' not in data:
        raise ValueError(f"RepetitionTime not found in {json_path.name}")
    return float(data['RepetitionTime'])


def impute_retained_confounds(confounds: np.ndarray, keep: np.ndarray):
    """Replace missing nuisance entries using finite retained values only.

    Excluded values never influence the fitted nuisance design. NaNs (such as
    unavailable first-frame motion derivatives) are mean-imputed; retained
    infinities or columns with no finite retained values are errors.
    """
    values = np.asarray(confounds, dtype=float).copy()
    keep = np.asarray(keep)
    if keep.shape != (values.shape[0],) or not np.isin(keep, [0, 1]).all():
        raise ValueError('Confound sample mask must be binary and match the original rows')
    keep = keep.astype(bool)
    retained = values[keep]
    if retained.size == 0 or np.isinf(retained).any():
        raise ValueError('Retained nuisance values must contain finite observations and no infinities')
    counts = np.isnan(retained).sum(axis=0)
    if np.any(np.isfinite(retained).sum(axis=0) == 0):
        raise ValueError('A nuisance column has no finite retained values; remove it or correct the source')
    means = np.nanmean(retained, axis=0)
    rows, cols = np.where(np.isnan(values))
    values[rows, cols] = means[cols]
    # Excluded infinities are placeholders only and cannot enter interpolation.
    values[~keep] = np.where(np.isfinite(values[~keep]), values[~keep], means)
    return values, counts.astype(int)
