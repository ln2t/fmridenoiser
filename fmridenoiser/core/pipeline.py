"""Participant-level denoising pipeline orchestration.

This module orchestrates the complete participant-level denoising workflow:
1. BIDS layout creation and fMRIPrep file discovery
2. Geometric consistency checking across all subjects
3. Resampling if needed
4. Determine temporal exclusions on the original acquisition grid
5. Censor-aware filtering and retained-sample nuisance regression
6. Output saving with BIDS-compliant names and JSON sidecars
7. HTML report generation
8. Brain mask copying from fMRIPrep outputs
"""

import logging
import json
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd

from fmridenoiser.config.defaults import DenoisingConfig
from fmridenoiser.config.loader import save_config
from fmridenoiser.io.bids import create_bids_layout, query_participant_files, find_derivative_regressor_files
from fmridenoiser.io.paths import create_dataset_description, validate_bids_dir
from fmridenoiser.io.readers import get_repetition_time, load_confounds
from fmridenoiser.io.masks import find_brain_masks, copy_brain_masks, resample_masks_to_reference
from fmridenoiser.preprocessing.resampling import (
    check_geometric_consistency,
    resample_to_reference,
    save_geometry_info,
)
from fmridenoiser.preprocessing.denoising import (
    denoise_image,
    compute_denoising_histogram_data,
    sha256_file,
)
from fmridenoiser.preprocessing.censoring import TemporalCensor
from fmridenoiser.utils.exceptions import BIDSError, FmriDenoiserError, PreprocessingError
from fmridenoiser.utils.logging import timer, log_section
from fmridenoiser.core.version import __version__


def run_denoising_pipeline(
    bids_dir: Path,
    output_dir: Path,
    config: DenoisingConfig,
    derivatives: Optional[Dict[str, Path]] = None,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, List[Path]]:
    """Run the complete participant-level denoising pipeline.

    This function orchestrates:
    1. BIDS layout creation and file discovery
    2. Geometric consistency checking (across ALL subjects)
    3. Resampling if needed
    4. Denoising (confound regression + temporal filtering)
    5. FD-based temporal censoring (if enabled)
    6. Output saving with BIDS-compliant names and JSON sidecars

    Args:
        bids_dir: Path to BIDS dataset root.
        output_dir: Path for output derivatives.
        config: DenoisingConfig instance with denoising parameters.
        derivatives: Optional dict mapping derivative names to paths.
            If None, looks for fmriprep in standard location.
        logger: Logger instance. If None, creates one.

    Returns:
        Dictionary with keys mapping to lists of output file paths:
            - 'denoised': List of denoised functional images
            - 'resampled': List of resampled images (if resampling needed)
            - 'censored': List of censored images (if censoring enabled)
            - 'masks': List of copied brain mask files

    Raises:
        BIDSError: If BIDS dataset or derivatives are invalid.
        FmriDenoiserError: If pipeline fails.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    config.validate()

    outputs = {
        'denoised': [],
        'resampled': [],
        'censored': [],
        'masks': [],
    }

    with timer(logger, "Participant-level denoising"):
        # === Step 1: Setup ===
        log_section(logger, "Setup")

        output_dir.mkdir(parents=True, exist_ok=True)
        create_dataset_description(output_dir, __version__)

        # Backup configuration
        config_backup_dir = output_dir / "config" / "backups"
        save_config(config, config_backup_dir)

        # Create BIDS layout
        layout = create_bids_layout(bids_dir, derivatives, logger)

        # Determine fMRIPrep directory path for mask copying
        fmriprep_dir = None
        if derivatives and 'fmriprep' in derivatives:
            fmriprep_dir = derivatives['fmriprep']
            if logger:
                logger.info(f"Using fMRIPrep derivatives: {fmriprep_dir}")
        else:
            # Check if bids_dir itself is an fMRIPrep directory using BIDSLayout
            is_fmriprep = _is_fmriprep_dir(layout, bids_dir, logger)
            if is_fmriprep:
                fmriprep_dir = bids_dir
                if logger:
                    logger.info(f"Detected fMRIPrep directory in input path: {bids_dir}")
            else:
                # Check for fMRIPrep in standard derivatives location
                default_fmriprep = bids_dir / "derivatives" / "fmriprep"
                if default_fmriprep.exists():
                    fmriprep_dir = default_fmriprep
                    if logger:
                        logger.info(f"Using fMRIPrep from standard location: {fmriprep_dir}")

        if fmriprep_dir is None and logger:
            logger.warning(
                "fMRIPrep derivatives directory not found. Brain masks will not be copied. "
                "You can specify it with: --derivatives fmriprep=/path/to/fmriprep"
            )

        # Validate requested participant labels exist in dataset
        available_subjects = set(layout.get_subjects())
        if config.subject:
            requested_subjects = config.subject if isinstance(config.subject, list) else [config.subject]
            missing_subjects = [s for s in requested_subjects if s not in available_subjects]
            if missing_subjects:
                suggestions = []
                for missing in missing_subjects:
                    similar = [s for s in available_subjects if missing.lower() in s.lower() or s.lower() in missing.lower()]
                    if similar:
                        suggestions.append(f"  '{missing}' - did you mean: {', '.join(sorted(similar)[:5])}?")
                    else:
                        suggestions.append(f"  '{missing}' - no similar IDs found")
                raise BIDSError(
                    f"Requested participant(s) not found in dataset:\n"
                    + "\n".join(suggestions) + "\n\n"
                    f"Available subjects ({len(available_subjects)} total): "
                    f"{', '.join(sorted(available_subjects)[:10])}"
                    + (f"... and {len(available_subjects) - 10} more" if len(available_subjects) > 10 else "")
                    + "\n\nNote: Specify participant labels WITHOUT the 'sub-' prefix."
                )

        # === Step 2: Query files ===
        log_section(logger, "File Discovery")

        entities = _build_entity_filter(config)
        files = query_participant_files(layout, entities, logger)

        n_files = len(files['func'])
        logger.info(f"Found {n_files} functional file(s) to process")

        if n_files == 0:
            raise BIDSError(
                "No functional files found matching the specified criteria.\n"
                "Please check your BIDS entities and fMRIPrep outputs."
            )

        # === Step 2b: Find extra regressor files ===
        extra_regressor_files = {}  # {source_key: [path_per_func_file]}
        if config.extra_regressors:
            log_section(logger, "External Regressor Discovery")
            for source_key, source_cols in config.extra_regressors.items():
                if derivatives is None or source_key not in derivatives:
                    raise BIDSError(
                        f"Regressor source '{source_key}' specified in --regressors "
                        f"but no matching --derivatives {source_key}=PATH was provided."
                    )
                derivative_path = derivatives[source_key]
                logger.info(f"Finding {source_key} regressor files from {derivative_path}")
                extra_regressor_files[source_key] = find_derivative_regressor_files(
                    bids_dir, derivative_path, files['func'], logger
                )
                logger.info(f"Found {len(extra_regressor_files[source_key])} {source_key} regressor file(s)")

        # === Step 3: Geometric harmonization (optional) ===
        log_section(logger, "Geometry Harmonization")

        reference_path = None
        reference_img = None
        is_consistent = True

        if config.harmonize_geometry:
            all_func_files = _get_all_functional_files(layout, entities, logger)

            if config.reference_functional_file == "first_functional_file":
                reference_path = Path(all_func_files[0])
                reference_img = nib.load(reference_path)
                logger.info(f"Using first functional file as reference: {reference_path.name}")
            else:
                reference_path = Path(config.reference_functional_file)
                reference_img = nib.load(reference_path)
                logger.info(f"Using custom reference: {reference_path}")

            is_consistent, geometries = check_geometric_consistency(
                all_func_files, logger, reference_file=reference_path
            )

            if not is_consistent:
                ref_shape = reference_img.shape[:3]
                ref_voxel = [float(reference_img.header.get_zooms()[i]) for i in range(3)]
                logger.info(f"Reference geometry: shape={ref_shape}, voxel size={ref_voxel} mm")
        else:
            logger.info("Geometry harmonization disabled; functional images will be processed as-is.")

        # === Step 4: Process each functional file ===
        log_section(logger, "Processing")

        current_subject = None
        current_session = None

        for i, (func_path, confounds_path) in enumerate(
            zip(files['func'], files['confounds'])
        ):
            func_path = Path(func_path)
            confounds_path = Path(confounds_path)

            logger.info(f"Processing file {i+1}/{n_files}: {func_path.name}")

            file_entities = _extract_entities_from_path(func_path)

            if config.denoising_strategy:
                file_entities['denoise'] = config.denoising_strategy

            resampling_info = None

            # Track subject for mask copying
            subject_id = file_entities.get('sub')
            session_id = file_entities.get('ses')
            
            # Copy masks when transitioning to a new subject/session
            if (current_subject is not None and 
                (subject_id != current_subject or session_id != current_session)):
                _copy_masks_for_subject(
                    fmriprep_dir, output_dir, 
                    current_subject, current_session, 
                    outputs, logger,
                    reference_img=reference_img if config.harmonize_geometry and not is_consistent else None
                )
            
            current_subject = subject_id
            current_session = session_id

            with timer(logger, f"  Subject {file_entities.get('sub', 'unknown')}"):
                # --- Resample if needed ---
                if config.harmonize_geometry and not is_consistent:
                    resampled_path = _get_output_path(
                        output_dir, file_entities, "resampled", "bold", ".nii.gz",
                        label=config.label, subfolder="func"
                    )

                    original_img = nib.load(func_path)

                    func_img = resample_to_reference(
                        func_path, reference_img, resampled_path, logger,
                    )
                    outputs['resampled'].append(resampled_path)

                    resampling_info = {
                        'resampled': True,
                        'reference_file': str(reference_path),
                        'original_shape': list(original_img.shape[:3]),
                        'original_voxel_size': [float(original_img.header.get_zooms()[i]) for i in range(3)],
                        'reference_shape': list(reference_img.shape[:3]),
                        'reference_voxel_size': [float(reference_img.header.get_zooms()[i]) for i in range(3)],
                        'final_shape': list(func_img.shape[:3]),
                        'final_voxel_size': [float(func_img.header.get_zooms()[i]) for i in range(3)],
                    }

                    geometry_path = resampled_path.with_suffix('').with_suffix('.json')
                    if not geometry_path.exists():
                        source_json = func_path.with_suffix('').with_suffix('.json')
                        save_geometry_info(
                            img=func_img,
                            output_path=geometry_path,
                            reference_path=reference_path,
                            reference_img=reference_img,
                            original_path=func_path,
                            original_img=original_img,
                            source_json=source_json,
                        )

                    input_for_denoise = resampled_path
                else:
                    func_img = nib.load(func_path)
                    input_for_denoise = func_path

                input_img_for_histogram = nib.load(input_for_denoise)

                # Determine exclusions before any temporal transformation.
                censor = None
                censoring_summary = None
                temporary_workspace = None
                legacy_denoised_path = _get_output_path(
                    output_dir, file_entities, "denoised", "bold", ".nii.gz",
                    label=config.label, subfolder="func"
                )
                if config.censoring.enabled:
                    censor, censoring_summary = _apply_temporal_censoring(
                        denoised_img=func_img, func_path=func_path,
                        confounds_path=confounds_path, config=config, logger=logger,
                    )
                    censoring_entity = censor.get_censoring_entity()
                    if censoring_entity:
                        file_entities['censoring'] = censoring_entity
                    if legacy_denoised_path.exists() and not config.overwrite:
                        raise PreprocessingError(
                            f"Legacy full-length output exists: {legacy_denoised_path}. "
                            "Use --overwrite to replace it with the explicit censoring representations."
                        )
                    censored_path = _get_output_path(
                        output_dir, file_entities, "censored", "bold", ".nii.gz",
                        label=config.label, subfolder="func"
                    )
                    temporary_workspace = TemporaryDirectory(prefix='fmridenoiser-clean-')

                # --- Denoise ---
                denoised_path = _get_output_path(
                    output_dir, file_entities, "denoised", "bold", ".nii.gz",
                    label=config.label, subfolder="func"
                )

                if temporary_workspace is not None:
                    # Full-grid intermediate never appears in the derivatives directory.
                    denoised_path = Path(temporary_workspace.name) / censored_path.name

                # Load and merge confounds from all sources
                preloaded_confounds = None
                preloaded_confound_names = None
                regressor_sources = None
                regressor_source_files = None

                if config.extra_regressors:
                    all_confounds = []
                    all_names = []
                    regressor_sources = {}
                    regressor_source_files = {}

                    # Load fMRIPrep confounds when requested.
                    if config.confounds:
                        fmriprep_confounds, fmriprep_names = load_confounds(
                            confounds_path, config.confounds, impute=False
                        )
                        all_confounds.append(fmriprep_confounds)
                        all_names.extend(fmriprep_names)
                        regressor_sources['fmriprep'] = list(fmriprep_names)
                        regressor_source_files['fmriprep'] = str(confounds_path)

                    # Load extra source confounds
                    for source_key, source_cols in config.extra_regressors.items():
                        extra_path = Path(extra_regressor_files[source_key][i])
                        extra_conf, extra_names = load_confounds(extra_path, source_cols, impute=False)
                        all_confounds.append(extra_conf)
                        all_names.extend(extra_names)
                        regressor_sources[source_key] = list(extra_names)
                        regressor_source_files[source_key] = str(extra_path)
                        logger.debug(
                            f"  Loaded {len(extra_names)} regressor(s) from {source_key}: "
                            f"{extra_names[:5]}{'...' if len(extra_names) > 5 else ''}"
                        )

                    if all_confounds:
                        preloaded_confounds = np.hstack(all_confounds)
                        preloaded_confound_names = all_names

                denoise_image(
                    input_for_denoise,
                    confounds_path,
                    config.confounds,
                    config.high_pass,
                    config.low_pass,
                    config.zscore,
                    config.detrend,
                    denoised_path,
                    logger,
                    overwrite=config.overwrite,
                    temporal_filtering=config.temporal_filtering,
                    preloaded_confounds=preloaded_confounds,
                    preloaded_confound_names=preloaded_confound_names,
                    regressor_sources=regressor_sources,
                    regressor_source_files=regressor_source_files,
                    sample_mask=censor.mask if censor is not None else None,
                )
                if censor is None:
                    outputs['denoised'].append(denoised_path)

                denoised_img = nib.load(denoised_path)

                # Compute denoising histogram data for QA
                denoising_histogram_data = compute_denoising_histogram_data(
                    original_img=input_img_for_histogram,
                    denoised_img=denoised_img,
                )

                # --- Publish the requested representations ---
                if censor is not None:
                    history = json.loads(denoised_path.with_suffix('').with_suffix('.json').read_text())
                    history['SaveUncensored'] = bool(config.censoring.save_uncensored)
                    history['OriginalSourceImage'] = str(func_path)
                    history['OriginalSourceImageSHA256'] = sha256_file(func_path)
                    history['ProcessedInputImage'] = history['SourceImage']
                    history['ProcessedInputImageSHA256'] = history['SourceImageSHA256']
                    history['SourceImage'] = str(func_path)
                    history['SourceImageSHA256'] = sha256_file(func_path)
                    baseline_sidecar_path = Path(temporary_workspace.name) / Path(history['BaselineImage']).name.replace('.nii.gz', '.json')
                    baseline_metadata = json.loads(baseline_sidecar_path.read_text())
                    baseline_metadata.update({'SourceImage': str(func_path), 'SourceImageSHA256': history['SourceImageSHA256'],
                                              'ProcessedInputImageSHA256': history['ProcessedInputImageSHA256']})
                    baseline_sidecar_path.write_text(json.dumps(baseline_metadata, indent=2))
                    if resampling_info is not None:
                        history['SpatialProcessing'] = resampling_info
                    if censored_path.exists() and not config.overwrite:
                        existing_path = censored_path.with_suffix('').with_suffix('.json')
                        existing = json.loads(existing_path.read_text()) if existing_path.exists() else {}
                        if (existing.get('ProcessingFingerprint') != history['ProcessingFingerprint']
                                or existing.get('SaveUncensored') != history['SaveUncensored']):
                            raise PreprocessingError(
                                'Existing censored output has different input contents, censor mask, '
                                'processing, or export settings. Use --overwrite or a new directory.'
                            )
                    censored_path.parent.mkdir(parents=True, exist_ok=True)
                    # Preserve baseline, regressors, and their sidecars for either representation.
                    for artifact in Path(temporary_workspace.name).iterdir():
                        if artifact != denoised_path:
                            shutil.copy2(artifact, censored_path.parent / artifact.name)
                    nib.save(censor.apply_to_image(denoised_img), censored_path)
                    mapping_path = _save_censoring_sidecar(
                        censored_path, censoring_summary, config, source_path=func_path,
                        tr=censor.tr, processing_metadata=history,
                    )
                    # Both representations inherit identical cleaning and censoring history.
                    history = json.loads(censored_path.with_suffix('').with_suffix('.json').read_text())
                    uncensored_path = _get_output_path(
                        output_dir, file_entities, "uncensored", "bold", ".nii.gz",
                        label=config.label, subfolder="func"
                    )
                    if config.censoring.save_uncensored:
                        nib.save(denoised_img, uncensored_path)
                        outputs.setdefault('uncensored', []).append(uncensored_path)
                        _write_uncensored_sidecar(
                            uncensored_path, mapping_path, source_path=func_path,
                            tr=censor.tr, processing_metadata=history,
                        )
                    elif config.overwrite:
                        for obsolete in (uncensored_path, uncensored_path.with_suffix('').with_suffix('.json')):
                            obsolete.unlink(missing_ok=True)
                    if config.overwrite:
                        # Old releases exposed an unmasked full-length desc-denoised image.
                        for obsolete in (legacy_denoised_path, legacy_denoised_path.with_suffix('').with_suffix('.json')):
                            obsolete.unlink(missing_ok=True)
                    outputs['censored'].append(censored_path)

                # --- Generate HTML Report ---
                _generate_denoising_report(
                    file_entities=file_entities,
                    config=config,
                    output_dir=output_dir,
                    confounds_path=confounds_path,
                    denoised_path=denoised_path,
                    logger=logger,
                    censoring_summary=censoring_summary,
                    denoising_histogram_data=denoising_histogram_data,
                    resampling_info=resampling_info,
                )
                if temporary_workspace is not None:
                    temporary_workspace.cleanup()

        # Copy masks for the last subject processed
        if current_subject is not None and fmriprep_dir:
            _copy_masks_for_subject(
                fmriprep_dir, output_dir,
                current_subject, current_session,
                outputs, logger,
                reference_img=reference_img if config.harmonize_geometry and not is_consistent else None
            )

        # === Summary ===
        log_section(logger, "Summary")

        logger.info(f"Processed {n_files} functional file(s)")
        logger.info(f"Generated {len(outputs['denoised'])} denoised output(s)")
        if outputs['censored']:
            logger.info(f"Generated {len(outputs['censored'])} censored output(s)")
        if outputs['masks']:
            logger.info(f"Copied {len(outputs['masks'])} brain mask file(s)")
        logger.info(f"Outputs saved to: {output_dir}")

    return outputs


def _apply_temporal_censoring(
    denoised_img: nib.Nifti1Image,
    func_path: Path,
    confounds_path: Path,
    config: DenoisingConfig,
    logger: logging.Logger,
) -> Tuple[TemporalCensor, Dict]:
    """Apply FD-based temporal censoring to functional data.

    Args:
        denoised_img: Denoised functional image.
        func_path: Original functional file path (for TR).
        confounds_path: Path to confounds file.
        config: DenoisingConfig instance.
        logger: Logger instance.

    Returns:
        Tuple of (censor, summary).
    """
    log_section(logger, "Temporal Censoring (FD-based)")

    n_volumes = denoised_img.shape[-1]

    # Get TR
    json_path = func_path.with_suffix('').with_suffix('.json')
    if json_path.exists():
        tr = get_repetition_time(json_path)
    else:
        if len(denoised_img.header.get_zooms()) > 3:
            tr = float(denoised_img.header.get_zooms()[3])
            unit = denoised_img.header.get_xyzt_units()[1]
            tr *= {'msec': .001, 'usec': .000001}.get(unit, 1.)
        else:
            raise PreprocessingError('Censoring requires a known TR in seconds; provide a RepetitionTime sidecar')

    if not np.isfinite(tr) or tr <= 0:
        raise PreprocessingError('Censoring requires a finite positive TR in seconds')
    logger.info(f"Functional data: {n_volumes} volumes, TR={tr}s")

    censor = TemporalCensor(
        config=config.censoring,
        n_volumes=n_volumes,
        tr=tr,
        logger=logger,
    )

    # Apply initial drop
    if config.censoring.drop_initial_volumes > 0:
        censor.apply_initial_drop()

    # Apply motion censoring
    if config.censoring.motion_censoring.enabled:
        confounds_df = pd.read_csv(confounds_path, sep='\t')
        censor.apply_motion_censoring(confounds_df)

    # Apply custom mask if provided
    if config.censoring.custom_mask_file:
        censor.apply_custom_mask(config.censoring.custom_mask_file)

    min_seg = config.censoring.motion_censoring.min_segment_length
    if min_seg > 0:
        censor.apply_segment_filtering(min_seg)

    # Validate
    censor.validate()

    summary = censor.get_summary()

    logger.info(
        f"Censoring result: {summary['n_retained']}/{summary['n_original']} volumes retained "
        f"({summary['fraction_retained']:.1%})"
    )

    return censor, summary


def _save_censoring_sidecar(
    censored_path: Path,
    censoring_summary: Dict,
    config: DenoisingConfig,
    source_path: Path,
    tr: float,
    processing_metadata: Optional[Dict] = None,
) -> Path:
    """Save censoring metadata as JSON sidecar."""
    mapping_path = censored_path.with_name(censored_path.name.replace("_desc-censored_bold.nii.gz", "_desc-samplemask_timeseries.tsv"))
    mapping_json_path = mapping_path.with_suffix('.json')
    mask = np.asarray(censoring_summary['mask'], dtype=bool)
    mapping = pd.DataFrame({
        'original_index': np.arange(mask.size, dtype=int),
        'time_seconds': np.arange(mask.size, dtype=float) * float(tr),
        'keep': mask.astype(int),
        'exclusion_reason': [
            ';'.join(censoring_summary.get('reasons', {}).get(str(index), []))
            for index in range(mask.size)
        ],
    })
    mapping.to_csv(mapping_path, sep='\t', index=False)
    mapping_json = {
        'ContractVersion': '1.0.0',
        'Description': 'Original-volume keep/drop mapping for a fmridenoiser censored derivative',
        'Columns': {
            'original_index': 'zero-based index in SourceImage',
            'time_seconds': 'acquisition time relative to the first stored input volume',
            'keep': '1 for retained, 0 for excluded',
            'exclusion_reason': 'semicolon-separated reasons, empty when retained',
        },
        'SourceImage': str(source_path),
        'SourceImageSHA256': sha256_file(source_path),
        'OriginalVolumes': int(mask.size),
        'RepetitionTime': float(tr),
        'TR': float(tr),
        'TimeOrigin': 'first stored input volume',
    }
    with mapping_json_path.open('w') as f:
        json.dump(mapping_json, f, indent=2)

    sidecar = dict(processing_metadata or {})
    sidecar.update({
        'Representation': 'physically_censored',
        'Description': 'Temporally censored denoised fMRI data produced by fmridenoiser',
        'CensoringEnabled': True,
        'DropInitialVolumes': config.censoring.drop_initial_volumes,
        'MotionCensoring': {
            'Enabled': config.censoring.motion_censoring.enabled,
            'FDThreshold_mm': config.censoring.motion_censoring.fd_threshold if config.censoring.motion_censoring.enabled else None,
            'FDColumn': config.censoring.motion_censoring.fd_column if config.censoring.motion_censoring.enabled else None,
            'ExtendBefore': config.censoring.motion_censoring.extend_before if config.censoring.motion_censoring.enabled else None,
            'ExtendAfter': config.censoring.motion_censoring.extend_after if config.censoring.motion_censoring.enabled else None,
            'MinSegmentLength': config.censoring.motion_censoring.min_segment_length if config.censoring.motion_censoring.enabled else None,
        },
        'VolumesOriginal': censoring_summary['n_original'],
        'VolumesRetained': censoring_summary['n_retained'],
        'VolumesCensored': censoring_summary['n_censored'],
        'FractionRetained': censoring_summary['fraction_retained'],
        'ReasonCounts': censoring_summary.get('reason_counts', {}),
        'SampleMask': str(mapping_path.name),
        'SourceImage': str(source_path),
        'TR': float(tr),
        'RepetitionTime': float(tr),
        'SourceImageSHA256': sha256_file(source_path),
        'SampleMaskSHA256': sha256_file(mapping_path),
        'DenoisedImageSHA256': sha256_file(censored_path),
    })

    sidecar_path = censored_path.with_suffix('').with_suffix('.json')
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    with sidecar_path.open('w') as f:
        json.dump(sidecar, f, indent=2)
    return mapping_path


def _write_uncensored_sidecar(
    uncensored_path: Path,
    mapping_path: Path,
    source_path: Path,
    tr: float,
    processing_metadata: Optional[Dict] = None,
) -> None:
    """Preserve all cleaning history while linking the original-time mask."""
    metadata = dict(processing_metadata or {})
    metadata.update({
        'Description': 'Full-length cleaned fMRI data with explicit excluded placeholders',
        'Representation': 'full_length_censor_aware',
        'CensoredValues': 'NaN placeholders; excluded positions must not enter downstream fitting or filtering',
        'SampleMask': mapping_path.name,
        'SampleMaskSHA256': sha256_file(mapping_path),
        'SourceImage': str(source_path), 'SourceImageSHA256': sha256_file(source_path),
        'RepetitionTime': float(tr), 'TR': float(tr),
        'DenoisedImageSHA256': sha256_file(uncensored_path),
    })
    uncensored_path.with_suffix('').with_suffix('.json').write_text(json.dumps(metadata, indent=2))


def _generate_denoising_report(
    file_entities: Dict[str, str],
    config: DenoisingConfig,
    output_dir: Path,
    confounds_path: Path,
    denoised_path: Path,
    logger: logging.Logger,
    censoring_summary: Optional[Dict] = None,
    denoising_histogram_data: Optional[Dict] = None,
    resampling_info: Optional[Dict] = None,
) -> Optional[Path]:
    """Generate HTML report for denoising.

    Args:
        file_entities: BIDS entities for the file.
        config: DenoisingConfig instance.
        output_dir: Output directory.
        confounds_path: Path to confounds file.
        denoised_path: Path to denoised output.
        logger: Logger instance.
        censoring_summary: Censoring summary dict.
        denoising_histogram_data: Histogram data for QA.
        resampling_info: Resampling information.

    Returns:
        Path to generated report, or None if generation failed.
    """
    try:
        from fmridenoiser.utils.reports import DenoisingReportGenerator

        log_section(logger, "Generating HTML Report")

        confounds_df = pd.read_csv(confounds_path, sep='\t')

        from fmridenoiser.io.readers import expand_confound_wildcards
        selected_confounds = expand_confound_wildcards(
            config.confounds, confounds_df.columns.tolist()
        )

        subject_id = file_entities.get('sub', 'unknown')
        session = file_entities.get('ses', '')
        task = file_entities.get('task', '')
        run = file_entities.get('run', '')

        subject_label = f"sub-{subject_id}"
        if session:
            subject_label += f"_ses-{session}"
        if task:
            subject_label += f"_task-{task}"
        if run:
            subject_label += f"_run-{run}"

        desc = config.denoising_strategy if config.denoising_strategy else "denoised"

        report = DenoisingReportGenerator(
            subject_id=subject_label,
            config=config,
            output_dir=output_dir,
            confounds_df=confounds_df,
            selected_confounds=selected_confounds,
            logger=logger,
            desc=desc,
            label=config.label,
            censoring_summary=censoring_summary,
            resampling_info=resampling_info,
        )

        if denoising_histogram_data is not None:
            report.add_denoising_histogram_data(denoising_histogram_data)

        cli_command = _build_cli_command(config, file_entities)
        report.set_command_line(cli_command)

        report_path = report.generate()

        logger.info(f"HTML report generated: {report_path}")
        return report_path

    except Exception as e:
        logger.warning(f"Failed to generate HTML report: {e}")
        logger.debug("Report generation error details:", exc_info=True)
        return None


def _build_cli_command(
    config: DenoisingConfig,
    file_entities: Dict[str, str],
) -> str:
    """Build a generic CLI command from the configuration for reproducibility."""
    parts = ["fmridenoiser /path/to/rawdata /path/to/derivatives participant"]

    subject = file_entities.get('subject') or file_entities.get('sub')
    if subject:
        parts.append(f"--participant-label {subject}")

    task = file_entities.get('task')
    if task:
        parts.append(f"--task {task}")

    session = file_entities.get('session') or file_entities.get('ses')
    if session:
        parts.append(f"--session {session}")

    run = file_entities.get('run')
    if run:
        parts.append(f"--run {run}")

    if config.denoising_strategy:
        parts.append(f"--strategy {config.denoising_strategy}")

    if config.confounds:
        confounds_str = " ".join(config.confounds)
        parts.append(f"--confounds {confounds_str}")

    if config.high_pass is not None:
        parts.append(f"--high-pass {config.high_pass}")

    if config.low_pass is not None:
        parts.append(f"--low-pass {config.low_pass}")

    if config.temporal_filtering.enabled:
        parts.append("--temporal-filtering")
        if config.temporal_filtering.sigma_seconds is not None:
            parts.append(f"--temporal-filter-sigma {config.temporal_filtering.sigma_seconds}")
        if config.temporal_filtering.restore_dc:
            parts.append("--temporal-filter-restore-dc")
        else:
            parts.append("--no-temporal-filter-restore-dc")

    if config.harmonize_geometry:
        parts.append("--harmonize-geometry")

    if config.censoring.enabled:
        c = config.censoring
        if c.drop_initial_volumes > 0:
            parts.append(f"--drop-initial {c.drop_initial_volumes}")
        if c.motion_censoring.enabled and c.motion_censoring.fd_threshold:
            parts.append(f"--fd-threshold {c.motion_censoring.fd_threshold}")
            extend = c.motion_censoring.extend_before or c.motion_censoring.extend_after
            if extend > 0:
                parts.append(f"--fd-extend {extend}")
            if c.motion_censoring.min_segment_length > 0:
                parts.append(f"--scrub {c.motion_censoring.min_segment_length}")

    if config.label:
        parts.append(f"--label {config.label}")

    return " ".join(parts)


def _build_entity_filter(config: DenoisingConfig) -> Dict[str, any]:
    """Build BIDS entity filter from config."""
    entities = {}
    if config.subject:
        entities['subject'] = config.subject
    if config.tasks:
        entities['task'] = config.tasks[0] if len(config.tasks) == 1 else config.tasks
    if config.sessions:
        entities['session'] = config.sessions[0] if len(config.sessions) == 1 else config.sessions
    if config.runs:
        entities['run'] = config.runs[0] if len(config.runs) == 1 else config.runs
    if config.spaces:
        entities['space'] = config.spaces[0] if len(config.spaces) == 1 else config.spaces
    return entities


def _get_all_functional_files(
    layout,
    entities: Dict,
    logger: logging.Logger,
) -> List[Path]:
    """Get ALL functional files for geometry check."""
    query = {
        'extension': 'nii.gz',
        'suffix': 'bold',
        'desc': 'preproc',
        'scope': 'derivatives',
    }
    if entities.get('space'):
        query['space'] = entities['space']

    all_files = layout.get(**query)
    logger.debug(f"Found {len(all_files)} total functional files for geometry check")
    return [Path(f.path) for f in all_files]


def _extract_entities_from_path(path: Path) -> Dict[str, str]:
    """Extract BIDS entities from filename."""
    entities = {}
    name = path.name
    for ext in ['.nii.gz', '.nii', '.json', '.tsv']:
        if name.endswith(ext):
            name = name[:-len(ext)]
            break
    parts = name.split('_')
    for part in parts[:-1]:
        if '-' in part:
            key, value = part.split('-', 1)
            entities[key] = value
    return entities


def _get_output_path(
    output_dir: Path,
    entities: Dict[str, str],
    desc: str,
    suffix: str,
    extension: str,
    label: Optional[str] = None,
    subfolder: Optional[str] = None,
) -> Path:
    """Build output path with BIDS naming."""
    sub_dir = output_dir / f"sub-{entities.get('sub', 'unknown')}"
    if entities.get('ses'):
        sub_dir = sub_dir / f"ses-{entities['ses']}"
    if subfolder:
        sub_dir = sub_dir / subfolder
    sub_dir.mkdir(parents=True, exist_ok=True)

    parts = []
    entity_order = ['sub', 'ses', 'task', 'acq', 'ce', 'rec', 'dir', 'run', 'echo', 'part',
                    'space', 'res', 'den', 'hemi', 'denoise', 'censoring']
    # Preserve additional source entities too; dropping res/acq/echo can overwrite
    # distinct acquisitions or processing grids that share subject/task/run.
    entity_order += sorted(key for key in entities if key not in entity_order
                           and key != 'desc' and not (key == 'label' and label))
    for key in entity_order:
        if key in entities and entities[key]:
            parts.append(f"{key}-{entities[key]}")
    if label:
        parts.append(f"label-{label}")
    parts.append(f"desc-{desc}")
    parts.append(suffix)

    filename = "_".join(parts) + extension
    return sub_dir / filename


def _copy_masks_for_subject(
    fmriprep_dir: Optional[Path],
    output_dir: Path,
    subject_id: str,
    session_id: Optional[str],
    outputs: Dict[str, List[Path]],
    logger: logging.Logger,
    reference_img: Optional[nib.Nifti1Image] = None,
) -> None:
    """Copy brain masks from fMRIPrep for a specific subject.
    
    Optionally resamples masks to reference image geometry if provided.
    
    Args:
        fmriprep_dir: Path to fMRIPrep derivatives directory
        output_dir: Output directory
        subject_id: Subject ID (without 'sub-' prefix)
        session_id: Optional session ID (without 'ses-' prefix)
        outputs: Dictionary to accumulate output paths
        logger: Logger instance
        reference_img: Optional reference image for resampling masks to reference geometry.
                      If provided, copied masks will be resampled. If None, masks are only copied.
    """
    if not fmriprep_dir:
        return
    
    try:
        # Find brain masks for this subject/session
        brain_masks = find_brain_masks(
            fmriprep_dir,
            subject_id,
            session=session_id,
            logger=logger,
        )
        
        # Copy masks if found
        if brain_masks['anat'] or brain_masks['func']:
            copied = copy_brain_masks(
                brain_masks,
                output_dir,
                subject_id,
                session=session_id,
                logger=logger,
            )
            n_copied = len(copied['anat']) + len(copied['func'])
            if n_copied > 0:
                outputs['masks'].extend(copied['anat'] + copied['func'])
                session_str = f" ses-{session_id}" if session_id else ""
                logger.info(f"Copied {n_copied} brain mask(s) for sub-{subject_id}{session_str}")
                
                # Resample masks to reference geometry if provided
                if reference_img is not None:
                    log_section(logger, f"Resampling Brain Masks for sub-{subject_id}{session_str}")
                    resampled = resample_masks_to_reference(
                        copied,
                        reference_img,
                        output_dir,
                        subject_id,
                        session=session_id,
                        logger=logger,
                    )
                    n_resampled = len(resampled['anat']) + len(resampled['func'])
                    if n_resampled > 0:
                        outputs['masks'].extend(resampled['anat'] + resampled['func'])
                        logger.info(f"Resampled {n_resampled} brain mask(s) to reference geometry")
                    else:
                        logger.warning("Failed to resample brain masks - using copied versions only")
                else:
                    logger.debug(f"No resampling needed (all images have consistent geometry)")
        else:
            session_str = f" ses-{session_id}" if session_id else ""
            logger.debug(f"No brain masks found for sub-{subject_id}{session_str}")
            
    except Exception as e:
        session_str = f" ses-{session_id}" if session_id else ""
        logger.warning(f"Failed to copy brain masks for sub-{subject_id}{session_str}: {e}")


def _is_fmriprep_dir(layout, path: Path, logger: Optional[logging.Logger] = None) -> bool:
    """Check if a directory is an fMRIPrep derivatives directory using BIDSLayout.
    
    This uses the BIDSLayout that was already created to check if we can find
    any preprocessed files. This is the most reliable way to detect fMRIPrep
    structure, as it handles all variations including session-level nesting.
    
    Args:
        layout: BIDSLayout instance for the directory
        path: Path to check
        logger: Optional logger for debugging
        
    Returns:
        True if directory appears to be fMRIPrep output, False otherwise
    """
    if not path.is_dir():
        if logger:
            logger.debug(f"Path is not a directory: {path}")
        return False
    
    try:
        # Try to query for preprocessed anatomical images
        anat_preproc = layout.get(
            extension='nii.gz',
            suffix='T1w',
            desc='preproc',
            scope='derivatives',
            invalid_filters='allow',
            return_type='file'
        )
        
        # If anatomical files found, this is likely fMRIPrep
        if anat_preproc:
            if logger:
                logger.debug(f"Found {len(anat_preproc)} preprocessed anatomical file(s) via BIDSLayout")
            return True
        
        # Try to query for preprocessed functional images
        func_preproc = layout.get(
            extension='nii.gz',
            suffix='bold',
            desc='preproc',
            scope='derivatives',
            invalid_filters='allow',
            return_type='file'
        )
        
        if func_preproc:
            if logger:
                logger.debug(f"Found {len(func_preproc)} preprocessed functional file(s) via BIDSLayout")
            return True
        
        # Try to query for brain masks (also indicates fMRIPrep)
        brain_masks = layout.get(
            extension='nii.gz',
            desc='brain_mask',
            scope='derivatives',
            invalid_filters='allow',
            return_type='file'
        )
        
        if brain_masks:
            if logger:
                logger.debug(f"Found {len(brain_masks)} brain mask file(s) via BIDSLayout")
            return True
        
        if logger:
            logger.debug(f"No preprocessed files found via BIDSLayout for {path}")
        return False
        
    except Exception as e:
        if logger:
            logger.debug(f"Error checking for fMRIPrep using BIDSLayout: {e}")
        return False