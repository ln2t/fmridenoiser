"""BIDS layout creation and file querying."""

from bids import BIDSLayout
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging

from fmridenoiser.io.paths import validate_bids_dir, validate_derivatives_dir


def create_bids_layout(
    bids_dir: Path,
    derivatives: Optional[Dict[str, Path]] = None,
    logger: Optional[logging.Logger] = None
) -> BIDSLayout:
    """Create BIDS layout with derivatives.
    
    Args:
        bids_dir: Path to BIDS dataset root
        derivatives: Dictionary mapping derivative names to paths
        logger: Optional logger instance
    
    Returns:
        BIDSLayout instance
    """
    validate_bids_dir(bids_dir)
    
    if logger:
        logger.info(f"Creating BIDS layout for {bids_dir}")
    
    derivatives_list = []
    
    if derivatives:
        for name, path in derivatives.items():
            validate_derivatives_dir(path, name)
            derivatives_list.append(str(path))
            if logger:
                logger.debug(f"  Adding {name} derivatives: {path}")
    else:
        default_fmriprep = bids_dir / "derivatives" / "fmriprep"
        if default_fmriprep.exists():
            derivatives_list.append(str(default_fmriprep))
            if logger:
                logger.debug(f"  Found fmriprep at default location: {default_fmriprep}")
    
    layout = BIDSLayout(
        str(bids_dir),
        derivatives=derivatives_list if derivatives_list else False,
        validate=False
    )
    
    if logger:
        n_subjects = len(layout.get_subjects())
        logger.info(f"Found {n_subjects} subject(s) in dataset")
    
    return layout


def query_participant_files(
    layout: BIDSLayout,
    entities: Dict[str, Any],
    logger: Optional[logging.Logger] = None
) -> Dict[str, list]:
    """Query fMRIPrep files for participant-level processing.
    
    Args:
        layout: BIDSLayout instance
        entities: Dictionary of BIDS entities for filtering
        logger: Optional logger instance
    
    Returns:
        Dictionary with keys 'func', 'json', 'confounds' containing file lists
    """
    query_params = {
        'extension': 'nii.gz',
        'suffix': 'bold',
        'desc': 'preproc',
        'scope': 'derivatives',
        'invalid_filters': 'allow',
    }
    
    if entities.get('subject'):
        query_params['subject'] = entities['subject']
    if entities.get('session'):
        query_params['session'] = entities['session']
    if entities.get('task'):
        query_params['task'] = entities['task']
    if entities.get('run'):
        query_params['run'] = entities['run']
    if entities.get('space'):
        query_params['space'] = entities['space']
    
    func_files = layout.get(**query_params)
    
    if logger:
        logger.info(f"Found {len(func_files)} functional image(s)")
    
    if len(func_files) == 0:
        relaxed_q = {k: v for k, v in query_params.items() if k != "desc"}
        try:
            candidate_files = layout.get(**relaxed_q)
        except Exception:
            candidate_files = []

        candidate_paths = [f.path for f in candidate_files][:10]

        raise ValueError(
            f"No functional images found matching criteria:\n"
            f"  {query_params}\n"
            f"Example candidate files (relaxed search without 'desc'): {candidate_paths}\n"
            f"Please check your BIDS entities and fMRIPrep outputs. If fMRIPrep "
            f"is in a non-standard location, specify it with --derivatives "
            f"(e.g., --derivatives fmriprep=/path/to/fmriprep)."
        )
    
    json_files = []
    confounds_files = []
    
    for func_file in func_files:
        json_files.append(func_file.path.replace('.nii.gz', '.json'))
        
        confounds_query = {
            'subject': func_file.entities['subject'],
            'suffix': 'timeseries',
            'desc': 'confounds',
            'extension': 'tsv',
            'scope': 'derivatives',
            'invalid_filters': 'allow',
        }
        
        for entity in ['session', 'task', 'run', 'acquisition', 'reconstruction', 'direction']:
            if entity in func_file.entities:
                confounds_query[entity] = func_file.entities[entity]
        
        confounds = layout.get(**confounds_query)
        
        if len(confounds) != 1:
            candidates = [item.path for item in confounds]
            raise ValueError(f'Expected exactly one confounds file for {func_file.filename}; found {len(confounds)}: {candidates}')
        
        confounds_files.append(confounds[0].path)
    
    return {
        'func': [f.path for f in func_files],
        'json': json_files,
        'confounds': confounds_files
    }


def find_derivative_regressor_files(
    bids_dir: Path,
    derivative_path: Path,
    func_file_paths: List[str],
    logger: Optional[logging.Logger] = None,
) -> List[str]:
    """Find regressor TSV files from a derivative directory for each functional file.

    For each functional file, queries the derivative BIDSLayout for a matching
    TSV file with suffix 'timeseries' or 'regressors'. Exactly one match must
    be found per functional file.

    Args:
        bids_dir: Path to BIDS dataset root (needed for BIDSLayout context)
        derivative_path: Path to the derivative directory to search
        func_file_paths: List of functional file paths to match against
        logger: Optional logger instance

    Returns:
        List of regressor TSV file paths, one per functional file

    Raises:
        ValueError: If zero or multiple matches found for any functional file
    """
    derivative_layout = BIDSLayout(
        str(bids_dir),
        derivatives=[str(derivative_path)],
        validate=False,
    )

    if logger:
        logger.debug(f"Searching for regressor files in {derivative_path}")

    regressor_files = []
    for func_path in func_file_paths:
        entities = _extract_bids_entities_from_path(func_path)

        query = {
            'extension': 'tsv',
            'scope': 'derivatives',
            'invalid_filters': 'allow',
        }
        for key in ['subject', 'session', 'task', 'run']:
            if entities.get(key):
                query[key] = entities[key]

        # Try both 'timeseries' and 'regressors' suffixes
        candidates = []
        for suffix in ['timeseries', 'regressors']:
            q = {**query, 'suffix': suffix}
            results = derivative_layout.get(**q)
            # Only keep files actually inside the derivative directory
            for r in results:
                if str(derivative_path) in r.path:
                    candidates.append(r)

        if len(candidates) == 0:
            raise ValueError(
                f"No regressor file found in {derivative_path} matching "
                f"entities {entities} (looked for *_timeseries.tsv and *_regressors.tsv)"
            )
        if len(candidates) > 1:
            paths = [c.path for c in candidates]
            raise ValueError(
                f"Multiple regressor files found in {derivative_path} matching "
                f"entities {entities}:\n  " + "\n  ".join(paths) +
                "\n\nExpected exactly one match."
            )

        regressor_files.append(candidates[0].path)

        if logger:
            logger.debug(f"  {Path(func_path).name} -> {Path(candidates[0].path).name}")

    return regressor_files


def _extract_bids_entities_from_path(filepath: str) -> Dict[str, str]:
    """Extract BIDS entities from a filename for querying.

    Maps short BIDS keys (sub, ses, task, run) to BIDSLayout query keys
    (subject, session, task, run).
    """
    name = Path(filepath).name
    for ext in ['.nii.gz', '.nii', '.json', '.tsv']:
        if name.endswith(ext):
            name = name[:-len(ext)]
            break

    entity_map = {'sub': 'subject', 'ses': 'session', 'task': 'task', 'run': 'run'}
    entities = {}
    for part in name.split('_'):
        if '-' in part:
            key, value = part.split('-', 1)
            if key in entity_map:
                entities[entity_map[key]] = value
    return entities
