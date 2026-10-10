"""Default configuration dataclasses for fMRI Denoiser."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path


@dataclass
class MotionCensoringConfig:
    """Configuration for motion-based censoring (FD-based scrubbing).
    
    Attributes:
        enabled: Whether motion censoring is enabled.
        fd_threshold: Framewise displacement threshold in mm (fMRIPrep reports FD in mm).
        fd_column: Column name for FD in confounds file.
        extend_before: Also censor N volumes before high-motion.
        extend_after: Also censor N volumes after high-motion.
        min_segment_length: Minimum contiguous segment length to keep (scrubbing).
    """
    enabled: bool = False
    fd_threshold: float = 0.5
    fd_column: str = "framewise_displacement"
    extend_before: int = 0
    extend_after: int = 0
    min_segment_length: int = 0


@dataclass
class CensoringConfig:
    """Configuration for temporal censoring in denoising.
    
    This covers FD-based motion censoring and dummy scan removal,
    which are preprocessing concerns. Condition-based masking is
    NOT handled here — it belongs in downstream analysis tools.
    
    Attributes:
        enabled: Master switch for censoring.
        drop_initial_volumes: Number of initial volumes to drop (dummy scans).
        motion_censoring: FD-based motion censoring configuration.
        custom_mask_file: Path to custom censoring mask TSV.
        min_volumes_retained: Minimum number of volumes required after censoring.
        min_fraction_retained: Minimum fraction of volumes required.
        warn_fraction_retained: Warn if retention falls below this.
    """
    enabled: bool = False
    drop_initial_volumes: int = 0
    motion_censoring: MotionCensoringConfig = field(default_factory=MotionCensoringConfig)
    custom_mask_file: Optional[Path] = None
    min_volumes_retained: int = 50
    min_fraction_retained: float = 0.3
    warn_fraction_retained: float = 0.5
    save_uncensored: bool = False


@dataclass
class TemporalFilteringConfig:
    """Configuration for optional temporal filtering before nuisance fitting.

    Attributes:
        enabled: Whether Gaussian temporal filtering is enabled.
        sigma_seconds: Gaussian sigma in seconds.
        restore_dc: Whether to restore the original DC component after filtering.
    """
    enabled: bool = False
    sigma_seconds: Optional[float] = None
    restore_dc: bool = True


@dataclass
class DenoisingConfig:
    """Configuration for the fMRI denoising pipeline.
    
    Attributes:
        subject: List of subject IDs to process
        tasks: List of task names to process
        sessions: List of session IDs to process
        runs: List of run IDs to process
        spaces: List of space names to process
        label: Custom label for output filenames
        denoising_strategy: Name of predefined denoising strategy (if used)
        confounds: List of confound column names for regression
        high_pass: High-pass filter cutoff in Hz (optional)
        low_pass: Low-pass filter cutoff in Hz (optional)
        zscore: Whether to z-score voxel time series during denoising
        detrend: Whether to detrend voxel time series during denoising
        temporal_filtering: Optional Gaussian temporal filtering before nuisance fitting
        ica_aroma: Use ICA-AROMA denoised files
        harmonize_geometry: Check geometry across all functional images and
            resample to a reference geometry when needed
        reference_functional_file: Reference image path or "first_functional_file"
        overwrite: Whether to re-denoise if files exist
        extra_regressors: Dict mapping derivative source keys to regressor column names
        censoring: Censoring configuration (FD-based + dummy scan removal)
    """
    
    # BIDS entity filters
    subject: Optional[List[str]] = None
    tasks: Optional[List[str]] = None
    sessions: Optional[List[str]] = None
    runs: Optional[List[str]] = None
    spaces: Optional[List[str]] = None
    
    # Custom label for output filenames
    label: Optional[str] = None
    
    # Denoising parameters
    denoising_strategy: Optional[str] = None
    confounds: List[str] = field(default_factory=list)
    high_pass: Optional[float] = None
    low_pass: Optional[float] = None
    zscore: bool = False
    detrend: bool = False
    temporal_filtering: TemporalFilteringConfig = field(default_factory=TemporalFilteringConfig)
    ica_aroma: bool = False
    harmonize_geometry: bool = False
    reference_functional_file: str = "first_functional_file"
    overwrite: bool = False
    
    # Extra regressors from non-fMRIPrep derivatives (e.g. retroicorix)
    extra_regressors: Dict[str, List[str]] = field(default_factory=dict)
    
    # Censoring configuration
    censoring: CensoringConfig = field(default_factory=CensoringConfig)
    
    def validate(self) -> None:
        """Validate configuration parameters.
        
        Raises:
            ValueError: If configuration is invalid
        """
        from fmridenoiser.config.validator import ConfigValidator
        
        validator = ConfigValidator()
        
        # Validate filter values
        if self.high_pass is not None:
            validator.validate_alpha(self.high_pass, "high_pass")
        if self.low_pass is not None:
            validator.validate_alpha(self.low_pass, "low_pass")
        if self.temporal_filtering.sigma_seconds is not None:
            validator.validate_positive(
                self.temporal_filtering.sigma_seconds,
                "temporal_filtering.sigma_seconds",
            )
        if self.temporal_filtering.enabled and self.temporal_filtering.sigma_seconds is None:
            validator.errors.append(
                "temporal_filtering.sigma_seconds must be set when temporal_filtering.enabled is true"
            )
        
        if self.temporal_filtering.enabled and self.censoring.enabled:
            validator.errors.append('Gaussian temporal filtering with censoring is unsupported; use --high-pass/--low-pass or disable Gaussian filtering')
        if self.temporal_filtering.enabled and (self.high_pass is not None or self.low_pass is not None):
            validator.errors.append('Choose one temporal filter family: Gaussian or Butterworth')
        if self.high_pass is not None and self.low_pass is not None and self.high_pass >= self.low_pass:
            validator.errors.append('high_pass must be less than low_pass')

        # Validate ICA-AROMA incompatibility with motion parameters
        if self.ica_aroma:
            motion_params = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
            motion_in_confounds = any(mp in self.confounds for mp in motion_params)
            if motion_in_confounds:
                validator.errors.append(
                    "ICA-AROMA is incompatible with motion parameters in confounds. "
                    "Remove motion parameters from confounds list."
                )
        
        validator.raise_if_errors()
