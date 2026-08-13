"""Functional image denoising."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import json
import csv
import nibabel as nib
from nilearn import image
import numpy as np

from fmridenoiser.io.readers import load_confounds, get_repetition_time
from fmridenoiser.utils.exceptions import PreprocessingError


def denoise_image(
    img_path: Path,
    confounds_path: Path,
    confound_names: List[str],
    high_pass: Optional[float],
    low_pass: Optional[float],
    zscore: bool,
    detrend: bool,
    output_path: Path,
    logger: logging.Logger,
    t_r: Optional[float] = None,
    overwrite: bool = True,
    preloaded_confounds: Optional[np.ndarray] = None,
    preloaded_confound_names: Optional[List[str]] = None,
    regressor_sources: Optional[Dict[str, List[str]]] = None,
    regressor_source_files: Optional[Dict[str, str]] = None,
) -> Path:
    """Denoise functional image using confound regression and filtering.
    
    Args:
        img_path: Path to functional image
        confounds_path: Path to confounds TSV file
        confound_names: List of confound column names to regress out
        high_pass: High-pass filter cutoff in Hz, or None to disable
        low_pass: Low-pass filter cutoff in Hz, or None to disable
        zscore: Whether to z-score voxel time series during denoising
        detrend: Whether to detrend voxel time series during denoising
        output_path: Path for denoised output
        logger: Logger instance
        t_r: Repetition time in seconds (will be read from JSON if None)
        overwrite: Whether to overwrite existing file
        preloaded_confounds: Optional pre-loaded confounds array (e.g. merged multi-source)
        preloaded_confound_names: Column names for preloaded confounds
        regressor_sources: Optional dict mapping source keys to column name lists (for sidecar)
        regressor_source_files: Optional dict mapping source keys to source TSV paths
    
    Returns:
        Path to denoised image
    """
    try:
        if preloaded_confounds is not None and preloaded_confound_names is not None:
            confounds = preloaded_confounds
            expanded_names = preloaded_confound_names
            logger.debug(f"  Using preloaded {len(expanded_names)} confound(s) from multiple sources")
        else:
            if confound_names:
                confounds, expanded_names = load_confounds(confounds_path, confound_names)
            else:
                confounds, expanded_names = None, []
                logger.debug("  No regressors selected; skipping confound regression")
        logger.debug(f"  Loaded {len(expanded_names)} confound(s): {expanded_names[:5]}{'...' if len(expanded_names) > 5 else ''}")

        if output_path.exists() and not overwrite:
            _validate_existing_denoised_file(
                output_path=output_path,
                confound_names=expanded_names,
                high_pass=high_pass,
                low_pass=low_pass,
                standardized=zscore,
                detrended=detrend,
                logger=logger,
            )
            _save_regressors_outputs(
                output_path=output_path,
                confounds=confounds,
                expanded_names=expanded_names,
                requested_confound_names=confound_names,
                regressor_sources=regressor_sources,
                regressor_source_files=regressor_source_files,
                default_source_file=confounds_path,
                overwrite_existing=False,
            )
            logger.info(f"Denoised file exists with matching parameters, skipping: {output_path.name}")
            return output_path

        logger.info(f"Denoising {img_path.name}")
        
        if t_r is None:
            json_path = img_path.with_suffix('').with_suffix('.json')
            if json_path.exists():
                t_r = get_repetition_time(json_path)
                logger.debug(f"  TR = {t_r}s")
            else:
                img = nib.load(img_path)
                if len(img.header.get_zooms()) > 3:
                    t_r = float(img.header.get_zooms()[3])
                    logger.debug(f"  TR from header = {t_r}s")
                else:
                    logger.warning("  No JSON sidecar and TR not in NIfTI header - filtering will not work correctly")
        
        img = nib.load(img_path)
        clean_kwargs = {
            'confounds': confounds,
            'standardize': 'zscore_sample' if zscore else False,
            'detrend': detrend,
            't_r': t_r,
        }
        if high_pass is not None:
            clean_kwargs['high_pass'] = high_pass
        if low_pass is not None:
            clean_kwargs['low_pass'] = low_pass

        cleaned = image.clean_img(img, **clean_kwargs)

        filter_desc = []
        if high_pass is not None:
            filter_desc.append(f"high_pass={high_pass}Hz")
        if low_pass is not None:
            filter_desc.append(f"low_pass={low_pass}Hz")
        if not filter_desc:
            filter_desc.append("no temporal filtering")

        logger.debug(
            "  Applied: %s, standardize=%s, detrend=%s",
            ", ".join(filter_desc),
            "zscore_sample" if zscore else "False",
            "True" if detrend else "False",
        )
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_filename(str(output_path))
        
        sidecar_data = {
            'Description': 'Denoised fMRI data produced by fmridenoiser',
            'Confounds': confound_names,
            'ExpandedConfounds': expanded_names,
            'HighPass_Hz': high_pass,
            'LowPass_Hz': low_pass,
            'Standardized': zscore,
            'Detrended': detrend,
            'RepetitionTime': t_r
        }

        if regressor_sources:
            sidecar_data['RegressorSources'] = regressor_sources
        
        sidecar_path = output_path.with_suffix('').with_suffix('.json')
        with sidecar_path.open('w') as f:
            json.dump(sidecar_data, f, indent=2)

        _save_regressors_outputs(
            output_path=output_path,
            confounds=confounds,
            expanded_names=expanded_names,
            requested_confound_names=confound_names,
            regressor_sources=regressor_sources,
            regressor_source_files=regressor_source_files,
            default_source_file=confounds_path,
            overwrite_existing=True,
        )
        
        logger.debug(f"  Saved to: {output_path}")
        return output_path
    
    except Exception as e:
        raise PreprocessingError(f"Failed to denoise {img_path.name}: {e}")


def compute_denoising_quality_metrics(
    original_img: nib.Nifti1Image,
    denoised_img: nib.Nifti1Image,
    mask_img: Optional[nib.Nifti1Image] = None
) -> dict:
    """Compute quality metrics for denoising.
    
    Returns:
        Dictionary with quality metrics (tSNR, std reduction, etc.)
    """
    original_data = original_img.get_fdata()
    denoised_data = denoised_img.get_fdata()
    
    if mask_img is not None:
        mask_data = mask_img.get_fdata().astype(bool)
        original_masked = original_data[mask_data]
        denoised_masked = denoised_data[mask_data]
    else:
        original_masked = original_data.reshape(-1, original_data.shape[-1])
        denoised_masked = denoised_data.reshape(-1, denoised_data.shape[-1])
    
    metrics = {}
    metrics['temporal_std_original'] = float(np.nanmean(np.nanstd(original_masked, axis=-1)))
    metrics['temporal_std_denoised'] = float(np.nanmean(np.nanstd(denoised_masked, axis=-1)))
    metrics['std_reduction_percent'] = float(
        100 * (1 - metrics['temporal_std_denoised'] / metrics['temporal_std_original'])
    )
    
    tsnr_original = np.nanmean(original_masked, axis=-1) / (np.nanstd(original_masked, axis=-1) + 1e-10)
    tsnr_denoised = np.nanmean(denoised_masked, axis=-1) / (np.nanstd(denoised_masked, axis=-1) + 1e-10)
    
    metrics['tsnr_original'] = float(np.nanmean(tsnr_original))
    metrics['tsnr_denoised'] = float(np.nanmean(tsnr_denoised))
    metrics['tsnr_improvement_percent'] = float(
        100 * (metrics['tsnr_denoised'] - metrics['tsnr_original']) / (metrics['tsnr_original'] + 1e-10)
    )
    
    return metrics


def compute_denoising_histogram_data(
    original_img: nib.Nifti1Image,
    denoised_img: nib.Nifti1Image,
    mask_img: Optional[nib.Nifti1Image] = None,
    n_bins: int = 100,
    subsample: int = 10
) -> dict:
    """Compute histogram data for before/after denoising comparison.
    
    The original data is z-scored for visualization, allowing meaningful
    comparison with the denoised data on the same scale.
    """
    original_data = original_img.get_fdata()
    denoised_data = denoised_img.get_fdata()
    
    if mask_img is not None:
        mask_data = mask_img.get_fdata().astype(bool)
    else:
        temporal_std = np.std(original_data, axis=-1)
        mask_data = temporal_std > 0
    
    original_masked = original_data[mask_data].flatten()
    denoised_masked = denoised_data[mask_data].flatten()
    
    original_masked = original_masked[~np.isnan(original_masked)]
    denoised_masked = denoised_masked[~np.isnan(denoised_masked)]
    
    if subsample > 1 and len(original_masked) > 100000:
        original_masked = original_masked[::subsample]
        denoised_masked = denoised_masked[::subsample]
    
    original_mean = np.mean(original_masked)
    original_std = np.std(original_masked)
    original_zscored = (original_masked - original_mean) / (original_std + 1e-10)
    
    original_stats = {
        'mean': float(np.mean(original_zscored)),
        'std': float(np.std(original_zscored)),
        'min': float(np.min(original_zscored)),
        'max': float(np.max(original_zscored)),
        'n_values': len(original_zscored),
        'raw_mean': float(original_mean),
        'raw_std': float(original_std)
    }
    
    denoised_stats = {
        'mean': float(np.mean(denoised_masked)),
        'std': float(np.std(denoised_masked)),
        'min': float(np.min(denoised_masked)),
        'max': float(np.max(denoised_masked)),
        'n_values': len(denoised_masked)
    }
    
    return {
        'original_data': original_zscored,
        'denoised_data': denoised_masked,
        'original_stats': original_stats,
        'denoised_stats': denoised_stats
    }


def _validate_existing_denoised_file(
    output_path: Path,
    confound_names: List[str],
    high_pass: Optional[float],
    low_pass: Optional[float],
    standardized: bool,
    detrended: bool,
    logger: logging.Logger,
) -> None:
    """Validate that existing denoised file matches current parameters."""
    sidecar_path = output_path.with_suffix('').with_suffix('.json')
    
    if not sidecar_path.exists():
        raise PreprocessingError(
            f"Cannot validate existing denoised file '{output_path.name}': "
            f"JSON sidecar not found. Delete existing file or set --overwrite to reprocess."
        )
    
    try:
        with sidecar_path.open('r') as f:
            existing_params = json.load(f)
    except json.JSONDecodeError as e:
        raise PreprocessingError(
            f"Cannot validate existing denoised file '{output_path.name}': "
            f"JSON sidecar is corrupted ({e}). Delete existing file or set --overwrite to reprocess."
        )
    
    expected_params = {
        'Confounds': sorted(confound_names),
        'HighPass_Hz': high_pass,
        'LowPass_Hz': low_pass,
        'Standardized': standardized,
        'Detrended': detrended,
    }
    
    existing_confounds = sorted(existing_params.get('Confounds', []))
    existing_high_pass = existing_params.get('HighPass_Hz')
    existing_low_pass = existing_params.get('LowPass_Hz')
    existing_standardized = existing_params.get('Standardized')
    existing_detrended = existing_params.get('Detrended')
    
    mismatches = []
    if existing_confounds != expected_params['Confounds']:
        mismatches.append(f"  - Confounds: existing={existing_confounds}, requested={expected_params['Confounds']}")
    if existing_high_pass != expected_params['HighPass_Hz']:
        mismatches.append(f"  - HighPass_Hz: existing={existing_high_pass}, requested={expected_params['HighPass_Hz']}")
    if existing_low_pass != expected_params['LowPass_Hz']:
        mismatches.append(f"  - LowPass_Hz: existing={existing_low_pass}, requested={expected_params['LowPass_Hz']}")
    if existing_standardized != expected_params['Standardized']:
        mismatches.append(
            f"  - Standardized: existing={existing_standardized}, requested={expected_params['Standardized']}"
        )
    if existing_detrended != expected_params['Detrended']:
        mismatches.append(
            f"  - Detrended: existing={existing_detrended}, requested={expected_params['Detrended']}"
        )
    
    if mismatches:
        mismatch_details = "\n".join(mismatches)
        raise PreprocessingError(
            f"Existing denoised file '{output_path.name}' was created with different parameters!\n\n"
            f"Parameter mismatches:\n{mismatch_details}\n\n"
            f"To resolve: delete existing file or set --overwrite to force reprocessing."
        )
    
    logger.debug(f"  Validated existing denoised file parameters match current configuration")


def _save_regressors_outputs(
    output_path: Path,
    confounds: Optional[np.ndarray],
    expanded_names: List[str],
    requested_confound_names: List[str],
    regressor_sources: Optional[Dict[str, List[str]]],
    regressor_source_files: Optional[Dict[str, str]],
    default_source_file: Optional[Path],
    overwrite_existing: bool,
) -> None:
    """Save BIDS-compliant regressors TSV and JSON sidecar for denoising outputs."""
    if confounds is None or not expanded_names:
        return

    regressors_tsv_path, regressors_json_path = _get_regressors_output_paths(output_path)
    if regressors_tsv_path.exists() and not overwrite_existing:
        return

    regressors_tsv_path.parent.mkdir(parents=True, exist_ok=True)

    with regressors_tsv_path.open('w', newline='') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(expanded_names)
        writer.writerows(confounds)

    resolved_sources = regressor_sources or {'fmriprep': list(expanded_names)}
    resolved_source_files = regressor_source_files or {}
    if not resolved_source_files and default_source_file is not None:
        resolved_source_files = {'fmriprep': str(default_source_file)}

    sidecar_data = {
        'Description': 'Regressors used for denoising confound regression',
        'RequestedConfounds': requested_confound_names,
        'ExpandedConfounds': expanded_names,
        'RegressorSources': resolved_sources,
        'RegressorSourceFiles': resolved_source_files,
        'Sampling': 'One row per fMRI volume',
        'NRows': int(confounds.shape[0]),
        'NRegressors': int(len(expanded_names)),
    }

    with regressors_json_path.open('w') as f:
        json.dump(sidecar_data, f, indent=2)


def _get_regressors_output_paths(denoised_output_path: Path) -> Tuple[Path, Path]:
    """Build regressors TSV/JSON paths mirroring a denoised bold filename."""
    name = denoised_output_path.name
    if name.endswith('.nii.gz'):
        stem = name[:-7]
    elif name.endswith('.nii'):
        stem = name[:-4]
    else:
        stem = denoised_output_path.stem

    if stem.endswith('_bold'):
        stem = stem[:-5]

    regressor_stem = f"{stem}_regressors"
    return (
        denoised_output_path.with_name(f"{regressor_stem}.tsv"),
        denoised_output_path.with_name(f"{regressor_stem}.json"),
    )
