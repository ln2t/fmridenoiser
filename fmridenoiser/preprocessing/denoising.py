"""Functional image denoising."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, cast
import logging
import json
import csv
import hashlib
import nilearn
import scipy
import nibabel as nib
from nilearn.signal import clean, butterworth
from scipy.interpolate import CubicSpline
import numpy as np
from scipy.ndimage import gaussian_filter1d

from fmridenoiser.config.defaults import TemporalFilteringConfig
from fmridenoiser.io.readers import load_confounds, get_repetition_time, impute_retained_confounds
from fmridenoiser.core.version import __version__
from fmridenoiser.utils.exceptions import PreprocessingError


def sha256_file(path: Path) -> str:
    """Identify an input by content rather than filename or modification date."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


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
    temporal_filtering: Optional[TemporalFilteringConfig] = None,
    preloaded_confounds: Optional[np.ndarray] = None,
    preloaded_confound_names: Optional[List[str]] = None,
    regressor_sources: Optional[Dict[str, List[str]]] = None,
    regressor_source_files: Optional[Dict[str, str]] = None,
    sample_mask: Optional[np.ndarray] = None,
) -> Path:
    """Clean retained observations on the original acquisition grid.

    Butterworth processing explicitly interpolates original-time retained
    observations, filters signals and nuisance columns, and fits retained rows. Linear drift is a nuisance column evaluated at original times,
    including when no frequency filter is selected. Excluded output positions
    are NaN placeholders, never observations. The separate baseline image is
    the retained voxel mean before any temporal transformation.
    """
    try:
        temporal_filtering = temporal_filtering or TemporalFilteringConfig()
        img = cast(nib.Nifti1Image, nib.load(img_path))
        if len(img.shape) != 4:
            raise ValueError('Denoising requires a four-dimensional image')
        n_volumes = img.shape[-1]
        keep = np.ones(n_volumes, dtype=bool) if sample_mask is None else np.asarray(sample_mask)
        if keep.shape != (n_volumes,) or not np.all(np.isin(keep, [0, 1])):
            raise ValueError('sample_mask must contain exactly one binary keep/drop value per original volume')
        keep = keep.astype(bool)
        if keep.sum() < 3:
            raise ValueError('At least three retained observations are required')
        if temporal_filtering.enabled and not keep.all():
            raise ValueError('Gaussian temporal filtering with censoring is not supported. Use --high-pass/--low-pass (Butterworth), or disable Gaussian filtering.')
        if temporal_filtering.enabled and (high_pass is not None or low_pass is not None):
            raise ValueError('Combining Gaussian and Butterworth temporal filters is unsupported; choose one filter family.')
        if t_r is None:
            json_path = img_path.with_suffix('').with_suffix('.json')
            if json_path.exists():
                t_r = get_repetition_time(json_path)
            else:
                zooms = img.header.get_zooms()
                t_r = float(zooms[3]) if len(zooms) > 3 else None
                unit = img.header.get_xyzt_units()[1]
                t_r = t_r * {'msec': .001, 'usec': .000001}.get(unit, 1.) if t_r is not None else None
        if t_r is None or not np.isfinite(t_r) or t_r <= 0:
            raise ValueError('A finite positive TR in seconds is required')
        nyquist = .5 / t_r
        for name, cutoff in [('high_pass', high_pass), ('low_pass', low_pass)]:
            if cutoff is not None and (not np.isfinite(cutoff) or not 0 < cutoff < nyquist):
                raise ValueError(f'{name} must be between zero and Nyquist ({nyquist:g} Hz)')
        if high_pass is not None and low_pass is not None and high_pass >= low_pass:
            raise ValueError('high_pass must be less than low_pass')
        if preloaded_confounds is not None and preloaded_confound_names is not None:
            confounds = np.asarray(preloaded_confounds, dtype=float).copy()
            expanded_names = list(preloaded_confound_names)
        elif confound_names:
            confounds, expanded_names = load_confounds(confounds_path, confound_names, impute=False)
        else:
            confounds, expanded_names = None, []
        imputed_counts = []
        if confounds is not None:
            if confounds.ndim == 1:
                confounds = confounds[:, None]
            if confounds.shape != (n_volumes, len(expanded_names)):
                raise ValueError('Confounds must match the original acquisition grid and selected column names')
            confounds, imputed = impute_retained_confounds(confounds, keep)
            imputed_counts = imputed.tolist()
        data = img.get_fdata().reshape((-1, n_volumes)).T
        if not np.isfinite(data[keep]).all():
            raise ValueError('Input image contains non-finite retained observations')
        baseline = data[keep].mean(axis=0)
        processing = {
            'Method': 'scipy.CubicSpline+nilearn.signal.butterworth+nilearn.signal.clean',
            'Software': 'fmridenoiser', 'SoftwareVersion': __version__,
            'ImplementationSHA256': sha256_file(Path(__file__)),
            'ConfoundMissingValuePolicy': 'mean_of_finite_retained_values',
            'ConfoundRetainedImputedCounts': imputed_counts, 'NilearnVersion': nilearn.__version__, 'SciPyVersion': scipy.__version__,
            'ButterworthOrder': 5 if high_pass is not None or low_pass is not None else None,
            'ButterworthPadding': 'odd_default_padlen' if high_pass is not None or low_pass is not None else None,
            'Filter': 'gaussian_highpass' if temporal_filtering.enabled else ('butterworth' if high_pass is not None or low_pass is not None else 'none'),
            'HighPass_Hz': high_pass, 'LowPass_Hz': low_pass,
            'GaussianSigmaSeconds': temporal_filtering.sigma_seconds if temporal_filtering.enabled else None,
            'GaussianRestoreDC': temporal_filtering.restore_dc if temporal_filtering.enabled else None,
            'Detrend': detrend, 'DetrendDefinition': 'original_acquisition_time_linear_nuisance' if detrend else 'none',
            'CensoringPolicy': 'interpolate_excluded_before_filter_then_fit_retained' if (high_pass is not None or low_pass is not None) else 'fit_retained_original_times',
            'Interpolation': 'cubic_spline_interior_no_edge_extrapolation' if (high_pass is not None or low_pass is not None) and not keep.all() else 'none',
            'Order': 'interpolate/filter_signals_and_nuisance,censor,regress,standardize',
            'Standardized': zscore,
        }
        source_hash = sha256_file(img_path)
        confound_hash = hashlib.sha256(np.asarray(confounds, dtype='<f8').tobytes()).hexdigest() if confounds is not None else None
        fingerprint_data = {'SourceImageSHA256': source_hash, 'ConfoundsSHA256': confound_hash,
                            'ExpandedConfounds': expanded_names, 'Keep': keep.astype(int).tolist(),
                            'RepetitionTime': t_r, 'TemporalProcessing': processing}
        fingerprint = hashlib.sha256(json.dumps(fingerprint_data, sort_keys=True).encode()).hexdigest()
        if output_path.exists() and not overwrite:
            metadata_path = output_path.with_suffix('').with_suffix('.json')
            metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            if metadata.get('ProcessingFingerprint') != fingerprint:
                raise ValueError('Existing output does not match current input contents, censor mask, or processing. Use --overwrite or a new output directory.')
            baseline_file = output_path.parent / metadata.get('BaselineImage', '')
            if (not baseline_file.is_file() or sha256_file(baseline_file) != metadata.get('BaselineImageSHA256')
                    or sha256_file(output_path) != metadata.get('DenoisedImageSHA256')):
                raise ValueError('Existing output or baseline artifact is missing or has changed; use --overwrite')
            return output_path
        fit_confounds = confounds.copy() if confounds is not None else None
        fit_names = list(expanded_names)
        if detrend:
            trend = np.arange(n_volumes, dtype=float)[:, None] * t_r
            fit_confounds = trend if fit_confounds is None else np.column_stack((fit_confounds, trend))
            fit_names.append('original_time_linear_drift')
        if fit_confounds is not None:
            design = np.column_stack((np.ones(keep.sum()), fit_confounds[keep]))
            if np.linalg.matrix_rank(design) >= keep.sum() - 1:
                raise ValueError('Too few retained observations for the nuisance design; reduce regressors or censoring')
        if temporal_filtering.enabled:
            sigma = temporal_filtering.sigma_seconds
            if sigma is None or not np.isfinite(sigma) or sigma <= 0:
                raise ValueError('Gaussian sigma must be finite and positive')
            def gaussian_highpass(values):
                residual = values - gaussian_filter1d(values, sigma=sigma / t_r, axis=0, mode='nearest')
                residual -= residual.mean(axis=0, keepdims=True)
                if temporal_filtering.restore_dc:
                    residual += values.mean(axis=0, keepdims=True)
                return residual
            data = gaussian_highpass(data)
            if fit_confounds is not None:
                fit_confounds = gaussian_highpass(fit_confounds)
        fit_keep = keep
        if high_pass is not None or low_pass is not None:
            retained_indices = np.flatnonzero(keep)
            first, last = retained_indices[0], retained_indices[-1]
            full_times = np.arange(n_volumes, dtype=float) * t_r
            interior_times = full_times[first:last + 1]
            if not keep.all():
                # Do not delegate interpolation to sample-mask internals: the
                # keep/drop complement must be boolean and edge extrapolation
                # would fabricate observations outside the retained support.
                data = CubicSpline(full_times[keep], data[keep], extrapolate=False)(interior_times)
                if fit_confounds is not None:
                    fit_confounds = CubicSpline(full_times[keep], fit_confounds[keep], extrapolate=False)(interior_times)
                fit_keep = keep[first:last + 1]
            data = butterworth(data, sampling_rate=1. / t_r, low_pass=low_pass, high_pass=high_pass)
            if fit_confounds is not None:
                fit_confounds = butterworth(fit_confounds, sampling_rate=1. / t_r, low_pass=low_pass, high_pass=high_pass)
        cleaned_retained = clean(
            data[fit_keep], confounds=fit_confounds[fit_keep] if fit_confounds is not None else None,
            detrend=False, standardize='zscore_sample' if zscore else None,
            standardize_confounds=True, filter=False, t_r=t_r,
        )
        if not np.isfinite(cleaned_retained).all():
            raise ValueError('Temporal cleaning produced non-finite retained observations')
        full = np.full((n_volumes, baseline.size), np.nan, dtype=float)
        full[keep] = cleaned_retained
        header = img.header.copy()
        if not np.issubdtype(header.get_data_dtype(), np.floating):
            header.set_data_dtype(np.float32)
        header.set_xyzt_units(t='sec')
        zooms = list(header.get_zooms()); zooms[3] = t_r; header.set_zooms(zooms)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(full.T.reshape(img.shape), img.affine, header), output_path)
        baseline_path = output_path.with_name(output_path.name.replace('_bold.nii.gz', '_mean.nii.gz'))
        if baseline_path == output_path:
            baseline_path = output_path.with_name(output_path.stem + '_mean.nii.gz')
        nib.save(nib.Nifti1Image(baseline.reshape(img.shape[:3]), img.affine), baseline_path)
        metadata = {
            'ContractVersion': '1.0.0', 'Description': 'Temporally cleaned fMRI data produced by fmridenoiser',
            'EstimatorSupport': 'cleaned_signal',
            'EstimatorNote': 'Regression on this cleaned signal is not guaranteed equivalent to joint fitting of an external target and nuisance regressors.',
            'SignalScaling': 'zscore_sample' if zscore else 'original_units',
            'DenoisedImageSHA256': sha256_file(output_path),
            'BaselineImage': baseline_path.name,
            'BaselineDefinition': 'retained_mean_before_temporal_cleaning',
            'BaselineImageSHA256': sha256_file(baseline_path),
            'SourceImage': str(img_path), 'SourceImageSHA256': source_hash,
            'RepetitionTime': t_r, 'Confounds': list(confound_names), 'ExpandedConfounds': expanded_names,
            'ConfoundsSHA256': confound_hash, 'Standardized': zscore, 'Detrended': detrend,
            'ConfoundsSourceFile': str(confounds_path),
            'ConfoundsSourceFileSHA256': sha256_file(confounds_path) if Path(confounds_path).is_file() else None,
            'HighPass_Hz': high_pass, 'LowPass_Hz': low_pass,
            'TemporalFilterEnabled': temporal_filtering.enabled,
            'TemporalFilterSigmaSeconds': temporal_filtering.sigma_seconds,
            'TemporalFilterRestoreDC': temporal_filtering.restore_dc,
            'TemporalProcessing': processing, 'ProcessingFingerprint': fingerprint,
            'Representation': 'full_length_censor_aware' if not keep.all() else 'full_length',
            'CensoredValues': 'NaN placeholders; excluded positions are not observations',
            'VolumesOriginal': n_volumes, 'VolumesRetained': int(keep.sum()),
        }
        if regressor_sources:
            metadata['RegressorSources'] = regressor_sources
        if regressor_source_files:
            metadata['RegressorSourceFiles'] = regressor_source_files
        effective_confounds = None
        if fit_confounds is not None:
            # Export the actual filtered pre-projection nuisance values without
            # losing their original rows when edge censoring trimmed the filter.
            effective_confounds = np.full((n_volumes, fit_confounds.shape[1]), np.nan)
            effective_confounds[keep] = fit_confounds[fit_keep]
        _save_regressors_outputs(output_path, effective_confounds, fit_names, confound_names,
                                 regressor_sources, regressor_source_files, confounds_path, True,
                                 sample_mask=keep, t_r=t_r)
        if fit_confounds is not None:
            metadata['RegressorsFile'] = _get_regressors_output_paths(output_path)[0].name
        output_path.with_suffix('').with_suffix('.json').write_text(json.dumps(metadata, indent=2))
        baseline_path.with_suffix('').with_suffix('.json').write_text(json.dumps({
            'Description': 'Retained-volume mean before temporal cleaning',
            'BaselineDefinition': metadata['BaselineDefinition'], 'SourceImage': str(img_path),
            'SourceImageSHA256': source_hash, 'VolumesRetained': int(keep.sum()),
            'ExcludedObservationsIncluded': False, 'SignalScaling': 'original_units',
        }, indent=2))
        return output_path
    except Exception as exc:
        raise PreprocessingError(f'Failed to denoise {img_path.name}: {exc}') from exc


def _apply_gaussian_temporal_filter(
    img: nib.Nifti1Image,
    sigma_seconds: Optional[float],
    restore_dc: bool,
    t_r: Optional[float],
    logger: logging.Logger,
) -> nib.Nifti1Image:
    """Apply Gaussian temporal filtering along the time axis."""
    if sigma_seconds is None:
        raise PreprocessingError("Gaussian temporal filtering requires sigma_seconds to be set")
    if t_r is None or t_r <= 0:
        raise PreprocessingError(
            "Gaussian temporal filtering requires a valid repetition time (TR) in seconds"
        )

    sigma_samples = sigma_seconds / t_r
    logger.debug(
        "  Applying Gaussian temporal filtering: sigma=%ss (%.3f samples), restore_dc=%s",
        sigma_seconds,
        sigma_samples,
        restore_dc,
    )

    data = img.get_fdata()
    lowpass = gaussian_filter1d(data, sigma=sigma_samples, axis=-1, mode='nearest')
    filtered = data - lowpass
    filtered = filtered - np.mean(filtered, axis=-1, keepdims=True)

    if restore_dc:
        filtered = filtered + np.mean(data, axis=-1, keepdims=True)

    return nib.Nifti1Image(filtered, img.affine, img.header)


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


def _save_regressors_outputs(
    output_path: Path,
    confounds: Optional[np.ndarray],
    expanded_names: List[str],
    requested_confound_names: List[str],
    regressor_sources: Optional[Dict[str, List[str]]],
    regressor_source_files: Optional[Dict[str, str]],
    default_source_file: Optional[Path],
    overwrite_existing: bool,
    sample_mask: Optional[np.ndarray] = None,
    t_r: Optional[float] = None,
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

    generated = [name for name in expanded_names if name == 'original_time_linear_drift']
    resolved_sources = dict(regressor_sources or {'fmriprep': [name for name in expanded_names if name not in generated]})
    resolved_source_files = dict(regressor_source_files or {})
    if generated:
        resolved_sources['fmridenoiser_generated'] = generated
        resolved_source_files['fmridenoiser_generated'] = 'original acquisition times (seconds)'
    if 'fmriprep' not in resolved_source_files and default_source_file is not None and resolved_sources.get('fmriprep'):
        resolved_source_files = {'fmriprep': str(default_source_file)}

    sidecar_data = {
        'Description': 'Regressors used for denoising confound regression',
        'RequestedConfounds': requested_confound_names,
        'ExpandedConfounds': expanded_names,
        'RegressorSources': resolved_sources,
        'RegressorSourceFiles': resolved_source_files,
        'Sampling': 'One row per original acquired volume; excluded values are NaN placeholders',
        'OriginalIndices': list(range(confounds.shape[0])),
        'TimeSeconds': (np.arange(confounds.shape[0], dtype=float) * t_r).tolist() if t_r is not None else None,
        'RetainedOriginalIndices': np.flatnonzero(sample_mask).tolist() if sample_mask is not None else list(range(confounds.shape[0])),
        'ValuesDefinition': 'Effective temporally transformed nuisance values at retained observations, before centering, scaling and QR projection',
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
